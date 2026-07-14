"""
Codificador de arquivos .obd (Object Builder Data - Tibia), versoes 1, 2 e 3.

Este modulo escreve o "irmao" do obd_extractor.py: em vez de ler um .obd,
serializa os dados ja extraidos de um .aec (via aec_extractor.py) de volta
para o formato binario que a ferramenta "Object Builder" consegue abrir.

Layout (comum as 3 versoes, LZMA "alone" no final):

  V1: u16 client_version | UTF (categoria) | propriedades (esquema legado,
      aqui sempre vazio: soh o byte 0xFF de encerramento) | 1 frame group
      (u8 width,height,[exactSize],layers,patternX,patternY,patternZ,frames)
      | sprites: u32 sprite_id, u32 data_size, <data_size> bytes de pixels

  V2: u16 obd_version(200) | u16 client_version | u8 categoria(1..4)
      | u32 posicao das texture patterns (preenchida depois) | propriedades
      (0xFF) | 1 frame group (mesmos campos do V1, + bloco de animacao
      quando frames>1: u8 animationMode, i32 loopCount, i8 startFrame,
      <frames> * (u32 min_ms, u32 max_ms)) | sprites: u32 sprite_id,
      exatos 4096 bytes de pixels (sem length-prefix)

  V3: igual ao V2, mas suporta multiplos frame groups (usado por outfits):
      se categoria == outfit, escreve u8 groupCount e, por grupo, u8
      group_type antes dos campos do frame group. Sprites usam length-prefix
      como no V1 (u32 sprite_id, u32 data_size, <data_size> bytes).

As propriedades do item (ground, container, stackable, light, elevation,
market, etc.) vem do campo 3 "flags" da Appearance (ver appearance_flags.py)
e sao escritas usando o mesmo esquema de flag-byte + parametros opcionais das
3 versoes (ver _write_properties). Quando nao ha AppearanceFlags disponivel,
grava-se apenas o byte de encerramento (0xFF), e o item abre normalmente no
Object Builder sem metadados semanticos - sprites, patterns e animacao ficam
100% corretos de qualquer forma.

Tamanho do sprite (width/height/exactSize)
-------------------------------------------
O formato OBD classico so' aceita blocos de sprite de exatos 32x32 pixels; um
item "grande" (ex.: 64x64) e' representado como varios blocos de 32x32
(width=2, height=2 = 4 blocos) em vez de um unico PNG grande. Ja' o .aec
moderno guarda o sprite inteiro como um unico PNG no tamanho real (ex.: um
unico PNG 64x64). Por isso, `compute_tile_geometry()` olha o tamanho real do
PNG (nao um valor fixo) para decidir width/height em blocos de 32x32, e
`split_sprite_to_tiles()` fatia cada PNG grande nesses blocos, na ordem
classica do Tibia (ultimo bloco da imagem primeiro: direita->esquerda,
baixo->cima). Sprites que ja' sao 32x32 nao sao fatiados nem redimensionados.
"""

from __future__ import annotations

import io
import lzma
import struct
from dataclasses import dataclass

from PIL import Image

from appearance_flags import AppearanceFlags

SPRITE_SIZE = 32
SPRITE_DATA_SIZE = SPRITE_SIZE * SPRITE_SIZE * 4  # 4096 bytes, ARGB

LAST_FLAG = 0xFF

CATEGORY_TO_VALUE = {"item": 1, "outfit": 2, "effect": 3, "missile": 4}

LZMA_DICT_SIZE = 1 << 20  # 1 MiB, mesmo valor usado pelo Object Builder

# flags de propriedades (identicos as 3 versoes do formato OBD)
GROUND = 0x00
GROUND_BORDER = 0x01
ON_BOTTOM = 0x02
ON_TOP = 0x03
CONTAINER = 0x04
STACKABLE = 0x05
FORCE_USE = 0x06
MULTI_USE = 0x07
WRITABLE = 0x08
WRITABLE_ONCE = 0x09
FLUID_CONTAINER = 0x0A
FLUID = 0x0B
UNPASSABLE = 0x0C
UNMOVEABLE = 0x0D
BLOCK_MISSILE = 0x0E
BLOCK_PATHFIND = 0x0F
NO_MOVE_ANIMATION = 0x10
PICKUPABLE = 0x11
HANGABLE = 0x12
HOOK_SOUTH = 0x13
HOOK_EAST = 0x14
ROTATABLE = 0x15
HAS_LIGHT = 0x16
DONT_HIDE = 0x17
TRANSLUCENT = 0x18
HAS_OFFSET = 0x19
HAS_ELEVATION = 0x1A
LYING_OBJECT = 0x1B
ANIMATE_ALWAYS = 0x1C
MINI_MAP = 0x1D
LENS_HELP = 0x1E
FULL_GROUND = 0x1F
IGNORE_LOOK = 0x20
CLOTH = 0x21
MARKET_ITEM = 0x22
DEFAULT_ACTION = 0x23
WRAPPABLE = 0x24
UNWRAPPABLE = 0x25
TOP_EFFECT = 0x26
USABLE = 0xFE


def lzma_alone_compress(data: bytes) -> bytes:
    """Comprime no formato LZMA "alone" com o tamanho descomprimido explicito.

    O `lzma.compress(..., format=FORMAT_ALONE)` do Python sempre grava o
    tamanho descomprimido como "desconhecido" (0xFFFFFFFFFFFFFFFF) no
    cabecalho de 13 bytes. O decoder LZMA embutido no Flash Player (usado
    pelo Object Builder via ByteArray.uncompress) nao aceita esse marcador
    de tamanho desconhecido e falha com "Error #1000" ja' dentro do
    uncompress(). Por isso aqui montamos o cabecalho manualmente com o
    tamanho real, igual ao que arquivos .obd genuinos trazem.
    """
    filters = [{"id": lzma.FILTER_LZMA1, "dict_size": LZMA_DICT_SIZE, "lc": 3, "lp": 0, "pb": 2}]
    payload = lzma.compress(data, format=lzma.FORMAT_RAW, filters=filters)
    header = bytes([0x5D]) + struct.pack("<I", LZMA_DICT_SIZE) + struct.pack("<Q", len(data))
    return header + payload


class ByteWriter:
    def __init__(self) -> None:
        self.buf = bytearray()

    def u8(self, v: int) -> None:
        self.buf += struct.pack("<B", v & 0xFF)

    def i8(self, v: int) -> None:
        self.buf += struct.pack("<b", v)

    def u16(self, v: int) -> None:
        self.buf += struct.pack("<H", v & 0xFFFF)

    def u32(self, v: int) -> None:
        self.buf += struct.pack("<I", v & 0xFFFFFFFF)

    def i32(self, v: int) -> None:
        self.buf += struct.pack("<i", v)

    def raw(self, data: bytes) -> None:
        self.buf += data

    def utf(self, s: str) -> None:
        # AS3 writeUTF: u16 com o tamanho em bytes + bytes UTF-8
        encoded = s.encode("utf-8")
        self.u16(len(encoded))
        self.raw(encoded)

    def patch_u32(self, position: int, v: int) -> None:
        self.buf[position:position + 4] = struct.pack("<I", v & 0xFFFFFFFF)


def _argb_bytes(img: Image.Image) -> bytes:
    """Converte um sprite 32x32 RGBA para o layout cru A,R,G,B esperado pelo OBD."""
    out = bytearray(SPRITE_DATA_SIZE)
    pixels = img.tobytes()  # R,G,B,A por pixel
    for i in range(0, len(pixels), 4):
        r, g, b, a = pixels[i:i + 4]
        out[i:i + 4] = bytes((a, r, g, b))
    return bytes(out)


def _sprite_png_size(png_bytes: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(png_bytes)) as img:
        return img.size


def compute_tile_geometry(sprite_pixels: list[bytes]) -> tuple[int, int, int]:
    """Determina width/height (em blocos de 32x32) e exactSize a partir do
    tamanho real do PNG do item (ex.: um item 64x64 vira width=2, height=2).

    O formato OBD classico so' aceita "sprites" de exatos 32x32; itens maiores
    (comuns em .aec/appearances.proto modernos, onde o item ja' vem como um
    unico PNG grande em vez de varios blocos de 32x32) precisam ser fatiados.
    """
    if not sprite_pixels:
        return 1, 1, SPRITE_SIZE
    w, h = _sprite_png_size(sprite_pixels[0])
    width_tiles = max(1, -(-w // SPRITE_SIZE))  # divisao com arredondamento pra cima
    height_tiles = max(1, -(-h // SPRITE_SIZE))
    exact_size = SPRITE_SIZE if (w % SPRITE_SIZE == 0 and h % SPRITE_SIZE == 0) else max(w, h)
    return width_tiles, height_tiles, exact_size


def split_sprite_to_tiles(png_bytes: bytes, width_tiles: int, height_tiles: int) -> list[bytes]:
    """Fatia um PNG grande (ex.: 64x64) em blocos de 32x32, na ordem classica
    do Tibia: o primeiro bloco da lista e' o canto inferior-direito da imagem,
    andando da direita pra esquerda e de baixo pra cima (mesma convencao do
    .spr classico para itens que ocupam mais de 1 tile)."""
    if width_tiles == 1 and height_tiles == 1:
        img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
        if img.size != (SPRITE_SIZE, SPRITE_SIZE):
            img = img.resize((SPRITE_SIZE, SPRITE_SIZE))
        return [_argb_bytes(img)]

    img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    tiles = []
    for y in range(height_tiles):
        for x in range(width_tiles):
            src_col = width_tiles - 1 - x
            src_row = height_tiles - 1 - y
            box = (
                src_col * SPRITE_SIZE, src_row * SPRITE_SIZE,
                src_col * SPRITE_SIZE + SPRITE_SIZE, src_row * SPRITE_SIZE + SPRITE_SIZE,
            )
            tiles.append(_argb_bytes(img.crop(box)))
    return tiles


@dataclass
class FrameGroupInput:
    group_type: int
    pattern_x: int
    pattern_y: int
    pattern_z: int
    layers: int
    frames: int
    durations_ms: list[tuple[int, int]]  # (min, max) por quadro
    sprite_ids: list[int]
    sprite_pixels: list[bytes]  # PNGs crus (na mesma ordem de sprite_ids)


def _write_properties(w: ByteWriter, flags: AppearanceFlags | None, market_name: str) -> None:
    f = flags or AppearanceFlags()

    if f.is_ground:
        w.u8(GROUND)
        w.u16(f.ground_speed)
    elif f.is_ground_border:
        w.u8(GROUND_BORDER)
    elif f.is_on_bottom:
        w.u8(ON_BOTTOM)
    elif f.is_on_top:
        w.u8(ON_TOP)

    if f.is_container:
        w.u8(CONTAINER)
    if f.stackable:
        w.u8(STACKABLE)
    if f.force_use:
        w.u8(FORCE_USE)
    if f.multi_use:
        w.u8(MULTI_USE)
    if f.writable:
        w.u8(WRITABLE)
        w.u16(f.max_text_length)
    if f.writable_once:
        w.u8(WRITABLE_ONCE)
        w.u16(f.max_text_length_once)
    if f.is_fluid_container:
        w.u8(FLUID_CONTAINER)
    if f.is_fluid_pool:
        w.u8(FLUID)
    if f.is_unpassable:
        w.u8(UNPASSABLE)
    if f.is_unmoveable:
        w.u8(UNMOVEABLE)
    if f.block_missile:
        w.u8(BLOCK_MISSILE)
    if f.block_pathfind:
        w.u8(BLOCK_PATHFIND)
    if f.no_move_animation:
        w.u8(NO_MOVE_ANIMATION)
    if f.pickupable:
        w.u8(PICKUPABLE)
    if f.hangable:
        w.u8(HANGABLE)
    if f.hook_south:
        w.u8(HOOK_SOUTH)
    if f.hook_east:
        w.u8(HOOK_EAST)
    if f.rotatable:
        w.u8(ROTATABLE)
    if f.has_light:
        w.u8(HAS_LIGHT)
        w.u16(f.light_level)
        w.u16(f.light_color)
    if f.dont_hide:
        w.u8(DONT_HIDE)
    if f.is_translucent:
        w.u8(TRANSLUCENT)
    if f.has_offset:
        w.u8(HAS_OFFSET)
        w.u16(f.offset_x)
        w.u16(f.offset_y)
    if f.has_elevation:
        w.u8(HAS_ELEVATION)
        w.u16(f.elevation)
    if f.is_lying_object:
        w.u8(LYING_OBJECT)
    if f.animate_always:
        w.u8(ANIMATE_ALWAYS)
    if f.mini_map:
        w.u8(MINI_MAP)
        w.u16(f.mini_map_color)
    if f.is_lens_help:
        w.u8(LENS_HELP)
        w.u16(f.lens_help)
    if f.is_full_ground:
        w.u8(FULL_GROUND)
    if f.ignore_look:
        w.u8(IGNORE_LOOK)
    if f.cloth:
        w.u8(CLOTH)
        w.u16(f.cloth_slot)
    if f.is_market_item:
        w.u8(MARKET_ITEM)
        w.u16(f.market_category)
        w.u16(f.market_trade_as)
        w.u16(f.market_show_as)
        name_bytes = (market_name or "").encode("iso-8859-1", errors="replace")
        w.u16(len(name_bytes))
        w.raw(name_bytes)
        w.u16(f.market_restrict_profession)
        w.u16(f.market_restrict_level)
    if f.has_default_action:
        w.u8(DEFAULT_ACTION)
        w.u16(f.default_action)
    if f.wrappable:
        w.u8(WRAPPABLE)
    if f.unwrappable:
        w.u8(UNWRAPPABLE)
    if f.top_effect:
        w.u8(TOP_EFFECT)
    if f.usable:
        w.u8(USABLE)

    w.u8(LAST_FLAG)


def _write_frame_group_body(
    w: ByteWriter, fg: FrameGroupInput, with_animation_header: bool,
    width_tiles: int, height_tiles: int, exact_size: int,
) -> None:
    w.u8(width_tiles)
    w.u8(height_tiles)
    if width_tiles > 1 or height_tiles > 1:
        w.u8(exact_size)
    w.u8(max(1, fg.layers))
    w.u8(max(1, fg.pattern_x))
    w.u8(max(1, fg.pattern_y))
    w.u8(max(1, fg.pattern_z))
    w.u8(max(1, fg.frames))

    if fg.frames > 1 and with_animation_header:
        w.u8(0)      # animationMode = ASYNCHRONOUS
        w.i32(0)     # loopCount = infinito
        w.i8(0)      # startFrame = 0
        durations = fg.durations_ms or [(100, 100)]
        for i in range(fg.frames):
            mn, mx = durations[i] if i < len(durations) else durations[-1]
            w.u32(mn)
            w.u32(mx)


def _write_sprites(
    w: ByteWriter, fg: FrameGroupInput, with_length_prefix: bool,
    width_tiles: int, height_tiles: int,
) -> None:
    total = len(fg.sprite_pixels)
    for i in range(total):
        sprite_id = fg.sprite_ids[i] if i < len(fg.sprite_ids) else i
        tiles = split_sprite_to_tiles(fg.sprite_pixels[i], width_tiles, height_tiles)
        for tile_pixels in tiles:
            w.u32(sprite_id)
            if with_length_prefix:
                w.u32(len(tile_pixels))
            w.raw(tile_pixels)


def encode_obd_v1(
    category: str, client_version: int, frame_group: FrameGroupInput,
    flags: AppearanceFlags | None = None, market_name: str = "",
) -> bytes:
    w = ByteWriter()
    w.u16(client_version)
    w.utf(category)
    _write_properties(w, flags, market_name)
    width_tiles, height_tiles, exact_size = compute_tile_geometry(frame_group.sprite_pixels)
    _write_frame_group_body(w, frame_group, False, width_tiles, height_tiles, exact_size)
    _write_sprites(w, frame_group, True, width_tiles, height_tiles)
    return lzma_alone_compress(bytes(w.buf))


def encode_obd_v2(
    category: str, client_version: int, frame_group: FrameGroupInput,
    flags: AppearanceFlags | None = None, market_name: str = "",
) -> bytes:
    w = ByteWriter()
    w.u16(200)  # OBD_VERSION_2
    w.u16(client_version)
    w.u8(CATEGORY_TO_VALUE.get(category, 1))

    sprites_position_offset = len(w.buf)
    w.u32(0)  # placeholder, preenchido abaixo

    _write_properties(w, flags, market_name)
    w.patch_u32(sprites_position_offset, len(w.buf))

    width_tiles, height_tiles, exact_size = compute_tile_geometry(frame_group.sprite_pixels)
    _write_frame_group_body(w, frame_group, True, width_tiles, height_tiles, exact_size)
    _write_sprites(w, frame_group, False, width_tiles, height_tiles)
    return lzma_alone_compress(bytes(w.buf))


def encode_obd_v3(
    category: str, client_version: int, frame_groups: list[FrameGroupInput],
    flags: AppearanceFlags | None = None, market_name: str = "",
) -> bytes:
    w = ByteWriter()
    w.u16(300)  # OBD_VERSION_3
    w.u16(client_version)
    w.u8(CATEGORY_TO_VALUE.get(category, 1))

    sprites_position_offset = len(w.buf)
    w.u32(0)

    _write_properties(w, flags, market_name)
    w.patch_u32(sprites_position_offset, len(w.buf))

    is_outfit = category == "outfit"
    if is_outfit:
        w.u8(len(frame_groups))

    for i, fg in enumerate(frame_groups):
        if is_outfit:
            w.u8(fg.group_type if len(frame_groups) > 1 else 1)
        width_tiles, height_tiles, exact_size = compute_tile_geometry(fg.sprite_pixels)
        _write_frame_group_body(w, fg, True, width_tiles, height_tiles, exact_size)
        _write_sprites(w, fg, True, width_tiles, height_tiles)

    return lzma_alone_compress(bytes(w.buf))


def encode_obd(
    category: str,
    client_version: int,
    frame_groups: list[FrameGroupInput],
    obd_version: int = 3,
    flags: AppearanceFlags | None = None,
    market_name: str = "",
) -> bytes:
    if not frame_groups:
        raise ValueError("Nenhum frame group para exportar.")

    if obd_version == 1:
        return encode_obd_v1(category, client_version, frame_groups[0], flags, market_name)
    elif obd_version == 2:
        return encode_obd_v2(category, client_version, frame_groups[0], flags, market_name)
    elif obd_version == 3:
        return encode_obd_v3(category, client_version, frame_groups, flags, market_name)
    else:
        raise ValueError(f"Versao OBD invalida: {obd_version} (use 1, 2 ou 3)")
