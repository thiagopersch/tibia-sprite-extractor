"""
Extrator de sprites do formato .obd (Object Builder Data - Tibia).

Como o formato funciona
------------------------
O arquivo .obd e' gerado pela ferramenta "Object Builder" para exportar um
unico objeto (item, outfit, effect ou missile) junto com seus sprites. Este
script suporta as versoes 1, 2 e 3 do formato (OBD_VERSION_1=100 ou client
version bruta, OBD_VERSION_2=200, OBD_VERSION_3=300).

O conteudo (a partir do byte 0) e' comprimido com LZMA no formato "alone"
(header classico de 13 bytes: 1 byte de propriedades + 4 bytes de dictionary
size + 8 bytes de tamanho descomprimido). Depois de descomprimido:

    -- cabecalho --
    v1: u16 client_version | UTF (u16 tamanho + bytes) categoria
    v2: u16 obd_version(200) | u16 client_version | u8 categoria(1..4)
        | u32 (ignorado, posicao das texture patterns)
    v3: igual ao v2 (mesmo cabecalho, obd_version=300)

    -- propriedades (v2/v3; v1 usa um esquema legado equivalente) --
    repete: u8 flag
        flag == 0xFF                -> fim das propriedades
        flag == 0x00 GROUND         -> u16 groundSpeed
        flag == 0x08 WRITABLE       -> u16 maxTextLength
        flag == 0x09 WRITABLE_ONCE  -> u16 maxTextLength
        flag == 0x16 HAS_LIGHT      -> u16 lightLevel, u16 lightColor
        flag == 0x19 HAS_OFFSET     -> u16 offsetX, u16 offsetY (i16 no v3 atual)
        flag == 0x1A HAS_ELEVATION  -> u16 elevation
        flag == 0x1D MINI_MAP       -> u16 miniMapColor
        flag == 0x1E LENS_HELP      -> u16 lensHelp
        flag == 0x21 CLOTH          -> u16 clothSlot
        flag == 0x22 MARKET_ITEM    -> u16 category, u16 tradeAs, u16 showAs,
                                        u16 nameLength, <nameLength> bytes (nome),
                                        u16 restrictProfession, u16 restrictLevel
        flag == 0x23 DEFAULT_ACTION -> u16 defaultAction
        outros flags conhecidos     -> sem parametros extras (apenas a flag)

    -- quantidade de frame groups --
    v1/v2: sempre 1 (implicito)
    v3:    se categoria == outfit, u8 groupCount; senao 1 (sem byte extra)

    -- por frame group (v3 outfit: u8 group_type antes de cada um) --
    u8 width, u8 height
    u8 exact_size          -> somente se width>1 ou height>1 (senao = 32)
    u8 layers
    u8 pattern_x, u8 pattern_y, u8 pattern_z
    u8 frames
    -- animacao (somente se frames > 1; ausente no v1) --
    u8  animation_mode
    i32 loop_count
    i8  start_frame
    repete <frames> vezes: u32 duration_min_ms, u32 duration_max_ms

    -- sprites do frame group --
    total = width*height*layers*pattern_x*pattern_y*pattern_z*frames
    repete <total> vezes:
        u32 sprite_id
        v1/v3: u32 data_size, <data_size> bytes de pixels
        v2:    exatos 4096 bytes de pixels (sem length-prefix)
    Os pixels sao 32x32 ARGB (A,R,G,B por pixel), ja' descomprimidos (o RLE
    do .spr classico nao se aplica ao conteudo de um .obd).

A ordem dos sprites e' a mesma usada no formato .dat/.spr classico:
    for frame in frames:
      for pattern_z in patternZ:
        for pattern_y in patternY:
          for pattern_x in patternX:
            for layer in layers:
              -> proximo sprite

Limitacao conhecida: para OBD v1, o esquema de "propriedades" (flags do item)
mudou varias vezes entre os clientes 7.10 e 10.10+ (6 variantes historicas).
Este script assume o esquema mais recente (flags 0x00-0x26 identicos ao v2/v3)
ao pular as propriedades; arquivos .obd v1 muito antigos (clientes < 8.60) com
flags legados incomuns podem nao ser lidos corretamente. Arquivos gerados pelo
aec_extractor.py nao sao afetados, pois sempre gravam a lista de propriedades
vazia.

Cada extracao cria uma subpasta com o nome do arquivo de origem dentro da
pasta de saida informada (ex.: "extracted/chest/..."), para que varios itens
extraidos na mesma pasta base nao se sobrescrevam.

Uso
---
    pip install pillow
    python obd_extractor.py chest.obd [pasta_saida]
    python obd_extractor.py --gui        (abre selecionar de arquivo)
"""

from __future__ import annotations

import json
import lzma
import sys
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

DEFAULT_SIZE = 32
LAST_FLAG = 0xFF

CATEGORY_BY_VALUE = {1: "item", 2: "outfit", 3: "effect", 4: "missile"}

# flag -> quantidade de campos extras u16 (todos u16, exceto MARKET_ITEM)
FLAG_EXTRA_U16_COUNT = {
    0x00: 1,  # GROUND -> groundSpeed
    0x08: 1,  # WRITABLE -> maxTextLength
    0x09: 1,  # WRITABLE_ONCE -> maxTextLength
    0x16: 2,  # HAS_LIGHT -> lightLevel, lightColor
    0x19: 2,  # HAS_OFFSET -> offsetX, offsetY
    0x1A: 1,  # HAS_ELEVATION -> elevation
    0x1D: 1,  # MINI_MAP -> miniMapColor
    0x1E: 1,  # LENS_HELP -> lensHelp
    0x21: 1,  # CLOTH -> clothSlot
    0x23: 1,  # DEFAULT_ACTION -> defaultAction
}
MARKET_ITEM_FLAG = 0x22


def lzma_alone_decompress(data: bytes) -> bytes:
    """Descomprime o payload LZMA "alone" (cabecalho classico de 13 bytes).

    Usa decompressao LZMA1 crua (FORMAT_RAW) em vez do `lzma.decompress(...,
    format=FORMAT_ALONE)` de alto nivel porque arquivos .obd escritos pelo
    obd_writer.py (ou por versoes antigas do Object Builder) podem trazer,
    apos o tamanho descomprimido declarado no cabecalho, bytes extras de
    marcador de fim de stream que o decoder de alto nivel do Python rejeita
    como "Corrupt input data". Aqui paramos assim que os `size` bytes
    esperados sao produzidos, igual a um decoder LZMA classico baseado em
    tamanho conhecido.
    """
    if len(data) < 13:
        raise ValueError("Arquivo .obd invalido: menor que o cabecalho LZMA (13 bytes).")

    props = data[0]
    dict_size = int.from_bytes(data[1:5], "little")
    size = int.from_bytes(data[5:13], "little")

    lc = props % 9
    rem = props // 9
    lp = rem % 5
    pb = rem // 5

    filters = [{"id": lzma.FILTER_LZMA1, "dict_size": dict_size, "lc": lc, "lp": lp, "pb": pb}]
    decompressor = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=filters)

    if size == 0xFFFFFFFFFFFFFFFF:
        return decompressor.decompress(data[13:])
    return decompressor.decompress(data[13:], max_length=size)


class Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def u8(self) -> int:
        v = self.data[self.pos]
        self.pos += 1
        return v

    def i8(self) -> int:
        v = int.from_bytes(self.data[self.pos:self.pos + 1], "little", signed=True)
        self.pos += 1
        return v

    def u16(self) -> int:
        v = int.from_bytes(self.data[self.pos:self.pos + 2], "little")
        self.pos += 2
        return v

    def u32(self) -> int:
        v = int.from_bytes(self.data[self.pos:self.pos + 4], "little")
        self.pos += 4
        return v

    def i32(self) -> int:
        v = int.from_bytes(self.data[self.pos:self.pos + 4], "little", signed=True)
        self.pos += 4
        return v

    def bytes(self, n: int) -> bytes:
        v = self.data[self.pos:self.pos + n]
        self.pos += n
        return v

    def utf(self) -> str:
        n = self.u16()
        return self.bytes(n).decode("utf-8", errors="replace")


@dataclass
class FrameDuration:
    minimum_ms: int
    maximum_ms: int


@dataclass
class ObdSprite:
    sprite_id: int
    pixels_argb: bytes  # 4096 bytes, ordem A,R,G,B por pixel, 32x32


@dataclass
class ObdFrameGroup:
    group_type: int
    width: int
    height: int
    exact_size: int
    layers: int
    pattern_x: int
    pattern_y: int
    pattern_z: int
    frames: int
    frame_durations: list[FrameDuration]
    sprites: list[ObdSprite] = field(default_factory=list)

    @property
    def total_sprites(self) -> int:
        return (
            self.width * self.height * self.layers
            * self.pattern_x * self.pattern_y * self.pattern_z * self.frames
        )

    @property
    def block_size(self) -> int:
        return max(1, self.width * self.height * self.layers * self.pattern_x * self.pattern_y * self.pattern_z)


@dataclass
class ObdThing:
    version: int
    client_version: int
    category: str
    flags: list[int]
    frame_groups: list[ObdFrameGroup] = field(default_factory=list)

    @property
    def sprites(self) -> list[ObdSprite]:
        return [s for fg in self.frame_groups for s in fg.sprites]


def _skip_properties(r: Reader) -> list[int]:
    flags = []
    while True:
        flag = r.u8()
        if flag == LAST_FLAG:
            break
        flags.append(flag)
        if flag == MARKET_ITEM_FLAG:
            r.u16()  # marketCategory
            r.u16()  # marketTradeAs
            r.u16()  # marketShowAs
            name_len = r.u16()
            r.bytes(name_len)
            r.u16()  # restrictProfession
            r.u16()  # restrictLevel
        else:
            for _ in range(FLAG_EXTRA_U16_COUNT.get(flag, 0)):
                r.u16()
    return flags


def _read_frame_group(r: Reader, group_type: int, with_animation: bool, length_prefixed_sprites: bool) -> ObdFrameGroup:
    width = r.u8()
    height = r.u8()
    exact_size = r.u8() if (width > 1 or height > 1) else DEFAULT_SIZE
    layers = r.u8()
    pattern_x = r.u8()
    pattern_y = r.u8()
    pattern_z = r.u8()
    frames = r.u8()

    frame_durations: list[FrameDuration] = []
    if frames > 1 and with_animation:
        r.u8()   # animation_mode
        r.i32()  # loop_count
        r.i8()   # start_frame
        for _ in range(frames):
            mn = r.u32()
            mx = r.u32()
            frame_durations.append(FrameDuration(mn, mx))

    fg = ObdFrameGroup(
        group_type=group_type,
        width=width,
        height=height,
        exact_size=exact_size,
        layers=layers,
        pattern_x=pattern_x,
        pattern_y=pattern_y,
        pattern_z=pattern_z,
        frames=frames,
        frame_durations=frame_durations,
    )

    for _ in range(fg.total_sprites):
        sprite_id = r.u32()
        if length_prefixed_sprites:
            data_size = r.u32()
            pixels = r.bytes(data_size)
        else:
            pixels = r.bytes(4096)
        fg.sprites.append(ObdSprite(sprite_id, pixels))

    return fg


def _decode_v1(raw: bytes) -> ObdThing:
    r = Reader(raw)
    client_version = r.u16()
    category = r.utf()
    if category not in ("item", "outfit", "effect", "missile"):
        category = category or "item"
    flags = _skip_properties(r)
    fg = _read_frame_group(r, group_type=0, with_animation=False, length_prefixed_sprites=True)
    return ObdThing(version=100, client_version=client_version, category=category, flags=flags, frame_groups=[fg])


def _decode_v2(raw: bytes) -> ObdThing:
    r = Reader(raw)
    version = r.u16()
    client_version = r.u16()
    category_value = r.u8()
    category = CATEGORY_BY_VALUE.get(category_value, f"desconhecida({category_value})")
    r.u32()  # posicao das texture patterns, nao usado
    flags = _skip_properties(r)
    fg = _read_frame_group(r, group_type=0, with_animation=True, length_prefixed_sprites=False)
    return ObdThing(version=version, client_version=client_version, category=category, flags=flags, frame_groups=[fg])


def _decode_v3(raw: bytes) -> ObdThing:
    r = Reader(raw)
    version = r.u16()
    client_version = r.u16()
    category_value = r.u8()
    category = CATEGORY_BY_VALUE.get(category_value, f"desconhecida({category_value})")
    r.u32()  # posicao das texture patterns, nao usado
    flags = _skip_properties(r)

    group_count = r.u8() if category == "outfit" else 1
    frame_groups = []
    for _ in range(group_count):
        group_type = r.u8() if category == "outfit" else 0
        fg = _read_frame_group(r, group_type=group_type, with_animation=True, length_prefixed_sprites=True)
        frame_groups.append(fg)

    return ObdThing(version=version, client_version=client_version, category=category, flags=flags, frame_groups=frame_groups)


def parse_obd(data: bytes) -> ObdThing:
    raw = lzma_alone_decompress(data)
    version = int.from_bytes(raw[0:2], "little")

    if version == 300:
        return _decode_v3(raw)
    elif version == 200:
        return _decode_v2(raw)
    elif version >= 710:
        # OBD v1: os dois primeiros bytes sao a client version, nao um marcador de versao OBD.
        return _decode_v1(raw)
    else:
        raise ValueError(f"Versao OBD desconhecida: {version}")


def sprite_to_image(sprite: ObdSprite, size: int = DEFAULT_SIZE) -> Image.Image:
    data = sprite.pixels_argb
    n_pixels = len(data) // 4
    img = Image.new("RGBA", (size, size))
    rgba_pixels = []
    for i in range(0, len(data), 4):
        a, r, g, b = data[i], data[i + 1], data[i + 2], data[i + 3]
        rgba_pixels.append((r, g, b, a))
    # completa caso o total de pixels seja menor que size*size (dado truncado/invalido)
    while len(rgba_pixels) < size * size:
        rgba_pixels.append((0, 0, 0, 0))
    img.putdata(rgba_pixels[:size * size])
    return img


def export_obd(thing: ObdThing, out_dir: Path) -> None:
    sprites_dir = out_dir / "sprites"
    sprites_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "version": thing.version,
        "client_version": thing.client_version,
        "category": thing.category,
        "flags": [hex(f) for f in thing.flags],
        "frame_groups": [],
    }

    for gi, fg in enumerate(thing.frame_groups):
        images = [sprite_to_image(s, fg.exact_size) for s in fg.sprites]
        for i, img in enumerate(images):
            img.save(sprites_dir / f"group{gi}_sprite_{i:03d}.png")

        metadata["frame_groups"].append({
            "group_type": fg.group_type,
            "width": fg.width,
            "height": fg.height,
            "exact_size": fg.exact_size,
            "layers": fg.layers,
            "pattern_x": fg.pattern_x,
            "pattern_y": fg.pattern_y,
            "pattern_z": fg.pattern_z,
            "frames": fg.frames,
            "durations_ms": [
                (fd.minimum_ms + fd.maximum_ms) // 2 or 100 for fd in fg.frame_durations
            ],
            "sprite_ids": [s.sprite_id for s in fg.sprites],
        })

        if not images:
            continue

        # Spritesheet horizontal com todos os sprites crus do grupo.
        w, h = images[0].size
        sheet = Image.new("RGBA", (w * len(images), h), (0, 0, 0, 0))
        for i, img in enumerate(images):
            sheet.paste(img, (i * w, 0))
        sheet.save(out_dir / f"spritesheet_group{gi}.png")

        # GIF animado (um sprite por quadro logico, na ordem em que aparecem).
        block = fg.block_size
        anim_frames = images[::block] if block > 1 else images
        if fg.frame_durations:
            durations = [(fd.minimum_ms + fd.maximum_ms) // 2 or 100 for fd in fg.frame_durations]
            while len(durations) < len(anim_frames):
                durations.append(durations[-1])
            durations = durations[:len(anim_frames)]
        else:
            durations = [100] * len(anim_frames)

        if anim_frames:
            anim_frames[0].save(
                out_dir / f"animation_group{gi}.gif",
                save_all=True,
                append_images=anim_frames[1:],
                duration=durations,
                loop=0,
                disposal=2,
                transparency=0,
            )

    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def extract(obd_path: Path, out_dir: Path) -> ObdThing:
    data = obd_path.read_bytes()
    thing = parse_obd(data)
    out_dir.mkdir(parents=True, exist_ok=True)
    export_obd(thing, out_dir)
    return thing


def run_cli(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 1
    obd_path = Path(argv[1])
    base_dir = Path(argv[2]) if len(argv) > 2 else obd_path.parent / "extracted"
    out_dir = base_dir / obd_path.stem

    if not obd_path.exists():
        print(f"Arquivo nao encontrado: {obd_path}")
        return 1

    thing = extract(obd_path, out_dir)

    print(
        f"OBD v{thing.version} | categoria: {thing.category} | "
        f"client version: {thing.client_version} | {len(thing.frame_groups)} frame group(s)"
    )
    for gi, fg in enumerate(thing.frame_groups):
        print(
            f"  group {gi}: {len(fg.sprites)} sprite(s), pattern={fg.pattern_x}x{fg.pattern_y}x{fg.pattern_z} "
            f"layers={fg.layers} frames={fg.frames} tamanho={fg.exact_size}x{fg.exact_size}"
        )
    print(f"Arquivos salvos em: {out_dir.resolve()}")
    return 0


def run_gui() -> int:
    import tkinter as tk
    from tkinter import filedialog, messagebox

    def selecionar_arquivo():
        arquivo = filedialog.askopenfilename(
            title="Selecione o arquivo .obd",
            filetypes=[("Arquivo OBD", "*.obd"), ("Todos os arquivos", "*.*")],
        )
        if not arquivo:
            return

        destino = filedialog.askdirectory(title="Selecione a pasta de saida")
        if not destino:
            return

        arquivo_path = Path(arquivo)
        out_dir = Path(destino) / arquivo_path.stem

        try:
            thing = extract(arquivo_path, out_dir)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Erro", f"Falha ao processar o arquivo:\n{exc}")
            return

        messagebox.showinfo(
            "Concluido",
            f"{len(thing.sprites)} sprite(s) extraidos ({thing.category}, OBD v{thing.version})!\n\n"
            f"PNGs, spritesheet e GIF salvos em:\n{out_dir}",
        )

    root = tk.Tk()
    root.title("Extrator de Sprites .OBD (Tibia)")
    root.geometry("380x140")
    root.resizable(False, False)

    tk.Label(
        root,
        text="Extrator de sprites de arquivos .OBD\n(PNG individuais + spritesheet + GIF animado)",
        font=("Segoe UI", 10, "bold"),
        justify="center",
    ).pack(pady=10)

    tk.Button(
        root,
        text="Selecionar arquivo .OBD",
        command=selecionar_arquivo,
        width=30,
        height=2,
    ).pack()

    root.mainloop()
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--gui":
        raise SystemExit(run_gui())
    if len(sys.argv) == 1:
        raise SystemExit(run_gui())
    raise SystemExit(run_cli(sys.argv))
