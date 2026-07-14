"""
Extrator de spritesheet do formato .aseprite / .ase (Aseprite).

Como o formato funciona
------------------------
O arquivo .aseprite e' binario, little-endian, com um HEADER fixo de 128
bytes seguido de N "frames" (um por quadro de animacao). Cada frame tem seu
proprio header de 16 bytes e uma lista de "chunks" (blocos) com tamanho e
tipo variaveis. Os chunks relevantes para reconstruir a imagem sao:

  HEADER (128 bytes)
    u32 file_size | u16 magic(0xA5E0) | u16 frames | u16 width | u16 height
    u16 color_depth (32=RGBA, 16=grayscale, 8=indexado) | u32 flags
    u16 speed_ms (deprecated) | ... | u8 transparent_index | ...
    u16 num_colors | ...

  Por frame:
    FRAME HEADER (16 bytes): u32 tamanho | u16 magic(0xF1FA) | u16 old_chunk_count
      | u16 duration_ms | u16 reservado | u32 new_chunk_count
    Chunks (u32 tamanho, u16 tipo, dados):
      0x2004 Layer     -> nome, visibilidade, tipo (normal/grupo/tilemap), opacidade
      0x2005 Cel       -> posicao (x,y), opacidade, dados de pixel (crus, RLE=zlib
                          ou "linked cel" que reusa os pixels de outro frame)
      0x2019 Palette   -> paleta de cores (usada so' quando color_depth=8)
      0x0004 / 0x0011  -> paletas legadas (8-bit e 6-bit por canal)
      0x2018 Tags      -> marcacoes de animacao (nome, frame inicial/final)
      outros           -> ignorados (color profile, user data, slices, etc.)

Cada frame final e' composto (de baixo pra cima) empilhando os "cels" de cada
layer visivel na posicao (x,y) do cel, respeitando a opacidade combinada da
layer e do cel. Layers do tipo "grupo" nao tem pixels proprios e sao
ignoradas na composicao (servem so' pra organizacao dentro do Aseprite).

A duracao de cada frame vem do campo "duration_ms" do proprio frame header;
quando ausente (0), cai pro "speed" (global, depreciado) do header principal.

Alem dos PNGs, spritesheet e GIF, tambem e' gerado um arquivo "<nome>.obd" no
formato usado pelo Object Builder (mesmo escritor usado por aec_extractor.py -
ver obd_writer.py), nas versoes 1, 2 ou 3 (--obd-version). O .aseprite nao tem
patterns de direcao/mount nem layers no sentido do Tibia (isso e' so' um
conceito do .aec) - cada frame de animacao vira um "SpritePhase" simples
(width=height=layers=patternX=patternY=patternZ=1, frames=N), do mesmo jeito
que um efeito simples em Tibia funciona. Como o .aseprite tambem nao carrega
"flags" de propriedades do item (isso so' existe no .aec), o .obd gerado
sempre tem a lista de propriedades vazia - use --category para definir a
categoria correta (item/outfit/effect/missile; a maioria dos .aseprite de
efeito usa "effect", que e' o padrao).

Cada extracao cria uma subpasta com o nome do arquivo de origem dentro da
pasta de saida informada (ex.: "extracted/PoisonEffect/..."), para que varios
itens extraidos na mesma pasta base nao se sobrescrevam.

Uso
---
    pip install pillow
    python aseprite_extractor.py PoisonEffect.aseprite [pasta_saida]
    python aseprite_extractor.py PoisonEffect.aseprite [pasta_saida] --obd-version 2 --category effect
    python aseprite_extractor.py --gui        (abre selecionar de arquivo)
"""

from __future__ import annotations

import io
import json
import struct
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from obd_writer import FrameGroupInput, encode_obd

MAGIC_HEADER = 0xA5E0
MAGIC_FRAME = 0xF1FA

CHUNK_OLD_PALETTE_04 = 0x0004
CHUNK_OLD_PALETTE_11 = 0x0011
CHUNK_LAYER = 0x2004
CHUNK_CEL = 0x2005
CHUNK_PALETTE = 0x2019
CHUNK_TAGS = 0x2018

PIXEL_SIZE_BY_DEPTH = {32: 4, 16: 2, 8: 1}


class Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def bytes(self, n: int) -> bytes:
        v = self.data[self.pos:self.pos + n]
        self.pos += n
        return v

    def u8(self) -> int:
        v = self.data[self.pos]
        self.pos += 1
        return v

    def u16(self) -> int:
        v = int.from_bytes(self.data[self.pos:self.pos + 2], "little")
        self.pos += 2
        return v

    def s16(self) -> int:
        v = int.from_bytes(self.data[self.pos:self.pos + 2], "little", signed=True)
        self.pos += 2
        return v

    def u32(self) -> int:
        v = int.from_bytes(self.data[self.pos:self.pos + 4], "little")
        self.pos += 4
        return v

    def string(self) -> str:
        n = self.u16()
        return self.bytes(n).decode("utf-8", errors="replace")


@dataclass
class Layer:
    name: str
    visible: bool
    layer_type: int  # 0=normal, 1=grupo, 2=tilemap
    opacity: int
    blend_mode: int


@dataclass
class Cel:
    layer_index: int
    x: int
    y: int
    opacity: int
    width: int = 0
    height: int = 0
    pixels: bytes = b""  # dados crus ja' decodificados (nativo do color depth)
    link_frame: int | None = None


@dataclass
class Frame:
    duration_ms: int
    cels: list[Cel] = field(default_factory=list)


@dataclass
class Tag:
    name: str
    from_frame: int
    to_frame: int
    direction: int


@dataclass
class AsepriteFile:
    width: int
    height: int
    color_depth: int
    transparent_index: int
    layers: list[Layer]
    frames: list[Frame]
    palette: dict[int, tuple[int, int, int, int]]
    tags: list[Tag]


def _parse_layer_chunk(r: Reader) -> Layer:
    flags = r.u16()
    layer_type = r.u16()
    r.u16()  # child level
    r.u16()  # default width (ignorado)
    r.u16()  # default height (ignorado)
    blend_mode = r.u16()
    opacity = r.u8()
    r.bytes(3)
    name = r.string()
    return Layer(name=name, visible=bool(flags & 1), layer_type=layer_type, opacity=opacity, blend_mode=blend_mode)


def _parse_cel_chunk(r: Reader, chunk_end: int, color_depth: int) -> Cel:
    layer_index = r.u16()
    x = r.s16()
    y = r.s16()
    opacity = r.u8()
    cel_type = r.u16()
    r.s16()  # z-index
    r.bytes(5)

    if cel_type == 0:  # dados crus
        w, h = r.u16(), r.u16()
        px_size = PIXEL_SIZE_BY_DEPTH[color_depth]
        pixels = r.bytes(w * h * px_size)
        return Cel(layer_index, x, y, opacity, w, h, pixels)
    elif cel_type == 1:  # cel "linkado" - reusa pixels de outro frame
        link_frame = r.u16()
        return Cel(layer_index, x, y, opacity, link_frame=link_frame)
    elif cel_type == 2:  # comprimido (zlib)
        w, h = r.u16(), r.u16()
        compressed = r.bytes(chunk_end - r.pos)
        pixels = zlib.decompress(compressed)
        return Cel(layer_index, x, y, opacity, w, h, pixels)
    else:  # cel_type == 3 (tilemap comprimido) - fora de escopo, sem pixels
        return Cel(layer_index, x, y, opacity)


def _parse_palette_chunk(r: Reader) -> dict[int, tuple[int, int, int, int]]:
    palette: dict[int, tuple[int, int, int, int]] = {}
    new_size = r.u32()
    first = r.u32()
    last = r.u32()
    r.bytes(8)
    for idx in range(first, last + 1):
        entry_flags = r.u16()
        red, green, blue, alpha = r.u8(), r.u8(), r.u8(), r.u8()
        if entry_flags & 1:
            r.string()
        palette[idx] = (red, green, blue, alpha)
    return palette


def _parse_old_palette_chunk(r: Reader, six_bit: bool) -> dict[int, tuple[int, int, int, int]]:
    palette: dict[int, tuple[int, int, int, int]] = {}
    scale = 4 if six_bit else 1  # 6-bit (0-63) -> 8-bit (0-255) aproximado
    packets = r.u16()
    idx = 0
    for _ in range(packets):
        skip = r.u8()
        count = r.u8()
        count = 256 if count == 0 else count
        idx += skip
        for _ in range(count):
            red, green, blue = r.u8() * scale, r.u8() * scale, r.u8() * scale
            palette[idx] = (min(red, 255), min(green, 255), min(blue, 255), 255)
            idx += 1
    return palette


def _parse_tags_chunk(r: Reader) -> list[Tag]:
    tags = []
    n_tags = r.u16()
    r.bytes(8)
    for _ in range(n_tags):
        from_frame, to_frame = r.u16(), r.u16()
        direction = r.u8()
        r.u16()  # repeat count
        r.bytes(6)
        r.bytes(3)  # cor deprecated
        r.u8()  # byte extra
        name = r.string()
        tags.append(Tag(name, from_frame, to_frame, direction))
    return tags


def parse_aseprite(data: bytes) -> AsepriteFile:
    r = Reader(data)

    r.u32()  # file_size
    magic = r.u16()
    if magic != MAGIC_HEADER:
        raise ValueError(f"Assinatura invalida: esperado 0xA5E0, encontrado {hex(magic)}")

    n_frames = r.u16()
    width = r.u16()
    height = r.u16()
    color_depth = r.u16()
    if color_depth not in PIXEL_SIZE_BY_DEPTH:
        raise ValueError(f"Color depth nao suportado: {color_depth}")
    r.u32()  # flags
    speed = r.u16()
    r.bytes(8)  # 2 dwords reservados
    transparent_index = r.u8()
    r.bytes(3)
    r.u16()  # num_colors
    r.bytes(2)  # pixel width/height (aspect ratio)
    r.bytes(2 + 2 + 2 + 2)  # grid x,y,width,height
    r.bytes(84)  # reservado

    layers: list[Layer] = []
    palette: dict[int, tuple[int, int, int, int]] = {}
    frames: list[Frame] = []
    tags: list[Tag] = []

    for _ in range(n_frames):
        frame_start = r.pos
        frame_bytes = r.u32()
        frame_magic = r.u16()
        if frame_magic != MAGIC_FRAME:
            raise ValueError(f"Frame com assinatura invalida: {hex(frame_magic)}")
        old_chunk_count = r.u16()
        frame_duration = r.u16()
        r.bytes(2)
        new_chunk_count = r.u32()
        chunk_count = new_chunk_count if new_chunk_count > 0 else old_chunk_count

        frame = Frame(duration_ms=frame_duration if frame_duration > 0 else speed)

        for _ in range(chunk_count):
            chunk_start = r.pos
            chunk_size = r.u32()
            chunk_type = r.u16()
            chunk_end = chunk_start + chunk_size

            if chunk_type == CHUNK_LAYER:
                layers.append(_parse_layer_chunk(r))
            elif chunk_type == CHUNK_CEL:
                frame.cels.append(_parse_cel_chunk(r, chunk_end, color_depth))
            elif chunk_type == CHUNK_PALETTE:
                palette.update(_parse_palette_chunk(r))
            elif chunk_type == CHUNK_OLD_PALETTE_04:
                palette.update(_parse_old_palette_chunk(r, six_bit=False))
            elif chunk_type == CHUNK_OLD_PALETTE_11:
                palette.update(_parse_old_palette_chunk(r, six_bit=True))
            elif chunk_type == CHUNK_TAGS:
                tags.extend(_parse_tags_chunk(r))
            # outros tipos de chunk (color profile, user data, slices, etc.)
            # sao ignorados - o cursor e' realinhado ao fim do chunk abaixo.

            r.pos = chunk_end

        frames.append(frame)
        r.pos = frame_start + frame_bytes

    # resolve "linked cels" (cel_type=1), que reusam os pixels de outro frame
    # na mesma layer, so' depois de todos os frames terem sido lidos.
    for frame in frames:
        for cel in frame.cels:
            if cel.link_frame is not None:
                src_cel = next(
                    (c for c in frames[cel.link_frame].cels if c.layer_index == cel.layer_index),
                    None,
                )
                if src_cel is not None:
                    cel.width, cel.height, cel.pixels = src_cel.width, src_cel.height, src_cel.pixels

    return AsepriteFile(
        width=width, height=height, color_depth=color_depth,
        transparent_index=transparent_index, layers=layers,
        frames=frames, palette=palette, tags=tags,
    )


def decode_cel_image(af: AsepriteFile, cel: Cel) -> Image.Image | None:
    if not cel.pixels or cel.width == 0 or cel.height == 0:
        return None

    if af.color_depth == 32:
        return Image.frombytes("RGBA", (cel.width, cel.height), cel.pixels)
    elif af.color_depth == 16:
        return Image.frombytes("LA", (cel.width, cel.height), cel.pixels).convert("RGBA")
    else:  # 8 = indexado
        rgba = bytearray(len(cel.pixels) * 4)
        for i, idx in enumerate(cel.pixels):
            r, g, b, a = af.palette.get(idx, (0, 0, 0, 0))
            if idx == af.transparent_index:
                a = 0
            rgba[i * 4:i * 4 + 4] = bytes((r, g, b, a))
        return Image.frombytes("RGBA", (cel.width, cel.height), bytes(rgba))


def render_frame(af: AsepriteFile, frame: Frame) -> Image.Image:
    canvas = Image.new("RGBA", (af.width, af.height), (0, 0, 0, 0))
    cels_by_layer = {c.layer_index: c for c in frame.cels}

    for layer_index, layer in enumerate(af.layers):
        if layer.layer_type != 0 or not layer.visible:
            continue  # so' layers "normais" e visiveis tem pixels pra compor
        cel = cels_by_layer.get(layer_index)
        if cel is None:
            continue
        tile = decode_cel_image(af, cel)
        if tile is None:
            continue

        combined_opacity = (layer.opacity * cel.opacity) / 255
        if combined_opacity < 255:
            red, green, blue, alpha = tile.split()
            alpha = alpha.point(lambda v: int(v * combined_opacity / 255))
            tile = Image.merge("RGBA", (red, green, blue, alpha))

        canvas.paste(tile, (cel.x, cel.y), tile)

    return canvas


def export_obd(
    af: AsepriteFile, images: list[Image.Image], out_path: Path,
    obd_version: int, client_version: int, category: str,
) -> None:
    """Gera <out_path> a partir dos frames ja' renderizados, no mesmo formato
    escrito por aec_extractor.py (ver obd_writer.py). O .aseprite nao tem
    patterns de direcao/mount nem flags de propriedades do item, entao o
    frame group sai sempre com pattern 1x1x1/1 layer e propriedades vazias -
    so' a animacao (frames + duracoes) e os sprites ficam preenchidos.
    """
    sprite_pixels = []
    for img in images:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        sprite_pixels.append(buf.getvalue())

    fg = FrameGroupInput(
        group_type=0,
        pattern_x=1,
        pattern_y=1,
        pattern_z=1,
        layers=1,
        frames=len(af.frames),
        durations_ms=[(fr.duration_ms, fr.duration_ms) for fr in af.frames],
        sprite_ids=[],
        sprite_pixels=sprite_pixels,
    )

    try:
        obd_bytes = encode_obd(category, client_version, [fg], obd_version)
    except Exception as exc:  # noqa: BLE001
        print(f"  aviso: falha ao gerar .obd: {exc}")
        return

    out_path.write_bytes(obd_bytes)


def export_aseprite(
    af: AsepriteFile, out_dir: Path, name: str,
    obd_version: int = 3, client_version: int = 1098, category: str = "effect",
) -> None:
    sprites_dir = out_dir / "sprites"
    sprites_dir.mkdir(parents=True, exist_ok=True)

    images = [render_frame(af, frame) for frame in af.frames]
    for i, img in enumerate(images):
        img.save(sprites_dir / f"sprite_{i:03d}.png")

    metadata = {
        "width": af.width,
        "height": af.height,
        "color_depth": af.color_depth,
        "frame_count": len(af.frames),
        "durations_ms": [fr.duration_ms for fr in af.frames],
        "layers": [{"name": l.name, "visible": l.visible, "type": l.layer_type} for l in af.layers],
        "tags": [{"name": t.name, "from": t.from_frame, "to": t.to_frame} for t in af.tags],
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    export_obd(af, images, out_dir / f"{name}.obd", obd_version, client_version, category)

    if not images:
        return

    # Spritesheet horizontal com todos os frames.
    w, h = images[0].size
    sheet = Image.new("RGBA", (w * len(images), h), (0, 0, 0, 0))
    for i, img in enumerate(images):
        sheet.paste(img, (i * w, 0))
    sheet.save(out_dir / "spritesheet.png")

    # GIF animado, respeitando a duracao real de cada frame.
    durations = [fr.duration_ms or 100 for fr in af.frames]
    images[0].save(
        out_dir / "animation.gif",
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
        disposal=2,
        transparency=0,
    )


def extract(
    aseprite_path: Path, out_dir: Path,
    obd_version: int = 3, client_version: int = 1098, category: str = "effect",
) -> AsepriteFile:
    data = aseprite_path.read_bytes()
    af = parse_aseprite(data)
    out_dir.mkdir(parents=True, exist_ok=True)
    export_aseprite(af, out_dir, aseprite_path.stem, obd_version, client_version, category)
    return af


def run_cli(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(add_help=True, description=__doc__.splitlines()[1])
    parser.add_argument("aseprite_path", type=Path)
    parser.add_argument("out_dir", type=Path, nargs="?")
    parser.add_argument(
        "--obd-version", type=int, choices=(1, 2, 3), default=3,
        help="Versao do .obd gerado (padrao: 3).",
    )
    parser.add_argument(
        "--client-version", type=int, default=1098,
        help="Client version gravada no cabecalho do .obd (padrao: 1098).",
    )
    parser.add_argument(
        "--category", choices=("item", "outfit", "effect", "missile"), default="effect",
        help="Categoria do objeto gravada no .obd (padrao: effect).",
    )
    args = parser.parse_args(argv[1:])

    aseprite_path: Path = args.aseprite_path
    base_dir: Path = args.out_dir or aseprite_path.parent / "extracted"
    out_dir = base_dir / aseprite_path.stem

    if not aseprite_path.exists():
        print(f"Arquivo nao encontrado: {aseprite_path}")
        return 1

    af = extract(aseprite_path, out_dir, args.obd_version, args.client_version, args.category)

    print(
        f"{af.width}x{af.height} | color depth: {af.color_depth} | "
        f"{len(af.frames)} frame(s) | {len(af.layers)} layer(s) | {len(af.tags)} tag(s)"
    )
    print(f"Arquivos salvos em: {out_dir.resolve()}")
    return 0


def run_gui() -> int:
    import tkinter as tk
    from tkinter import filedialog, messagebox

    def selecionar_arquivo():
        arquivo = filedialog.askopenfilename(
            title="Selecione o arquivo .aseprite",
            filetypes=[("Arquivo Aseprite", "*.aseprite;*.ase"), ("Todos os arquivos", "*.*")],
        )
        if not arquivo:
            return

        destino = filedialog.askdirectory(title="Selecione a pasta de saida")
        if not destino:
            return

        arquivo_path = Path(arquivo)
        out_dir = Path(destino) / arquivo_path.stem

        try:
            af = extract(arquivo_path, out_dir)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Erro", f"Falha ao processar o arquivo:\n{exc}")
            return

        messagebox.showinfo(
            "Concluido",
            f"{len(af.frames)} frame(s) extraidos ({af.width}x{af.height})!\n\n"
            f"PNGs, spritesheet e GIF salvos em:\n{out_dir}",
        )

    root = tk.Tk()
    root.title("Extrator de Spritesheet .ASEPRITE")
    root.geometry("380x140")
    root.resizable(False, False)

    tk.Label(
        root,
        text="Extrator de spritesheet de arquivos .ASEPRITE\n(PNG individuais + spritesheet + GIF animado)",
        font=("Segoe UI", 10, "bold"),
        justify="center",
    ).pack(pady=10)

    tk.Button(
        root,
        text="Selecionar arquivo .ASEPRITE",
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
