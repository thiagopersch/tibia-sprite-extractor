"""
Extrator de sprites do formato Appearances.aec (Tibia / OTClient / Canary).

Como o formato funciona
------------------------
O arquivo .aec e' uma serializacao Protobuf do schema oficial "appearances.proto"
usado pelo cliente da CipSoft (e reaproveitado por OTClient/Canary). A raiz do
arquivo e' uma mensagem "Appearances" com uma lista repetida de "Appearance"
(campo 1). Cada "Appearance" contem:

  campo 1 (varint)      -> id da aparencia
  campo 2 (bytes, N)    -> um ou mais "FrameGroup" (idle, andando, etc.)
      campo 1 (varint)      -> tipo do frame group
      campo 3 (bytes)       -> "SpriteInfo"
          campo 1 (varint)      -> pattern_width
          campo 2 (varint)      -> pattern_height
          campo 3 (varint)      -> pattern_depth
          campo 4 (varint)      -> layers
          campo 5 (varint, N)   -> sprite_id (um por sprite, so' informativo aqui)
          campo 6 (bytes)       -> "Animation"
              campo 6 (bytes, N)    -> "SpritePhase" { 1: duration_min_ms, 2: duration_max_ms }
  campo 3 (bytes)       -> flags da aparencia (mercado, etc. - ignorado aqui)
  campo 7 (bytes, N)    -> sprites PNG "crus", nesta variante do arquivo, embutidos
                            na propria ordem em que sao usados pelos frame groups

A mensagem raiz "Appearances" segue o schema oficial com objetos separados por
categoria: campo 1 = item, campo 2 = outfit, campo 3 = effect, campo 4 =
missile. Esse numero de campo e' usado aqui para preencher a categoria de
cada Appearance.

A ordem de um sprite dentro de um frame e' dada por:
    for frame in frames:
      for pattern_z in depth:
        for pattern_y in height:
          for pattern_x in width:
            for layer in layers:
              -> proximo sprite

Quando width*height*depth*layers == 1 (caso comum para itens simples, efeitos,
etc.) cada sprite embutido corresponde exatamente a um quadro de animacao, e a
reconstrucao do GIF e' direta usando a duracao (em ms) de cada SpritePhase.
Quando esse produto e' > 1 (outfits com varias camadas/direcoes, por exemplo)
varios sprites formam um unico "quadro logico"; este script exporta os PNGs
crus individualmente e monta uma spritesheet, mas o GIF de animacao usa apenas
o primeiro sprite de cada bloco como preview (compor camadas de outfit
corretamente exigiria aplicar mascara de cor/addon/mount, fora do escopo aqui).

Alem dos PNGs, spritesheet e GIF, cada appearance tambem gera um arquivo
"appearance_<id>.obd", no formato usado pela ferramenta Object Builder
(ver obd_writer.py), nas versoes 1, 2 ou 3 (--obd-version). As propriedades
reais do item (ground/container/stackable/light/market/etc., campo 3 da
Appearance) sao lidas e gravadas automaticamente no .obd - ver
appearance_flags.py. OBD v1/v2 suportam apenas 1 frame group por objeto; se a
appearance tiver mais de um (outfits com idle+andando), use --obd-version 3
para exportar todos.

Cada extracao cria uma subpasta com o nome do arquivo .aec dentro da pasta de
saida informada (ex.: "extracted/Appearances/appearance_<id>/..."), para que
appearances de arquivos .aec diferentes extraidos na mesma pasta base nao se
sobrescrevam.

Uso
---
    pip install pillow
    python aec_extractor.py Appearances.aec [pasta_saida]
    python aec_extractor.py Appearances.aec [pasta_saida] --obd-version 2 --client-version 860
    python aec_extractor.py --gui        (abre selecionar de arquivo)
"""

from __future__ import annotations

import io
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from appearance_flags import AppearanceFlags, parse_appearance_flags
from obd_writer import FrameGroupInput, encode_obd

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------------------
# Leitor generico de Protobuf (wire format), sem dependencia de .proto/protoc
# ---------------------------------------------------------------------------

def read_varint(data: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = data[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            break
        shift += 7
    return result, pos


def iter_fields(data: bytes):
    """Itera (numero_do_campo, wire_type, valor) de uma mensagem protobuf.

    wire_type 0 -> valor e' int (varint)
    wire_type 1 -> valor e' bytes de 8 bytes (fixed64)
    wire_type 2 -> valor e' bytes (length-delimited)
    wire_type 5 -> valor e' bytes de 4 bytes (fixed32)
    """
    pos = 0
    n = len(data)
    while pos < n:
        tag, pos = read_varint(data, pos)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if wire_type == 0:
            val, pos = read_varint(data, pos)
        elif wire_type == 1:
            val, pos = data[pos:pos + 8], pos + 8
        elif wire_type == 2:
            length, pos = read_varint(data, pos)
            val, pos = data[pos:pos + length], pos + length
        elif wire_type == 5:
            val, pos = data[pos:pos + 4], pos + 4
        else:
            # wire type desconhecido/nao suportado (grupos legados) - aborta
            break
        yield field_num, wire_type, val


def fields_by_number(data: bytes, number: int, wire_type: int = 2) -> list:
    return [val for num, wt, val in iter_fields(data) if num == number and wt == wire_type]


def first_varint(data: bytes, number: int, default: int = 0) -> int:
    for num, wt, val in iter_fields(data):
        if num == number and wt == 0:
            return val
    return default


# ---------------------------------------------------------------------------
# Estruturas de alto nivel
# ---------------------------------------------------------------------------

@dataclass
class SpritePhase:
    duration_min: int
    duration_max: int

    @property
    def duration_ms(self) -> int:
        d = (self.duration_min + self.duration_max) // 2
        return d if d > 0 else 100


@dataclass
class FrameGroup:
    group_type: int
    pattern_width: int
    pattern_height: int
    pattern_depth: int
    layers: int
    sprite_id_count: int
    sprite_ids: list[int]
    phases: list[SpritePhase]
    sprites: list[bytes] = field(default_factory=list)  # preenchido depois

    @property
    def block_size(self) -> int:
        return max(1, self.pattern_width * self.pattern_height * self.pattern_depth * self.layers)

    @property
    def frame_count(self) -> int:
        n_sprites = len(self.sprites) if self.sprites else self.sprite_id_count
        bs = self.block_size
        return max(1, n_sprites // bs) if bs else n_sprites


# campo raiz -> categoria do objeto, conforme appearances.proto oficial
# (Appearances { object=1, outfit=2, effect=3, missile=4 })
CATEGORY_BY_ROOT_FIELD = {1: "item", 2: "outfit", 3: "effect", 4: "missile"}


@dataclass
class Appearance:
    appearance_id: int
    category: str
    frame_groups: list[FrameGroup]
    all_sprites: list[bytes]
    flags: AppearanceFlags = field(default_factory=AppearanceFlags)
    name: str = ""


def parse_sprite_info(blob: bytes) -> tuple[int, int, int, int, int, list[int], list[SpritePhase]]:
    pattern_width = first_varint(blob, 1, 1)
    pattern_height = first_varint(blob, 2, 1)
    pattern_depth = first_varint(blob, 3, 1)
    layers = first_varint(blob, 4, 1)
    sprite_ids: list[int] = []
    phases: list[SpritePhase] = []
    for num, wt, val in iter_fields(blob):
        if num == 5 and wt == 0:
            sprite_ids.append(val)
        elif num == 6 and wt == 2:
            # Animation
            for anum, awt, aval in iter_fields(val):
                if anum == 6 and awt == 2:
                    dmin = first_varint(aval, 1, 100)
                    dmax = first_varint(aval, 2, dmin)
                    phases.append(SpritePhase(dmin, dmax))
    return pattern_width, pattern_height, pattern_depth, layers, len(sprite_ids), sprite_ids, phases


def parse_frame_group(blob: bytes) -> FrameGroup:
    group_type = first_varint(blob, 1, 0)
    sprite_info_list = fields_by_number(blob, 3)
    if sprite_info_list:
        pw, ph, pd, layers, sid_count, sprite_ids, phases = parse_sprite_info(sprite_info_list[0])
    else:
        pw, ph, pd, layers, sid_count, sprite_ids, phases = 1, 1, 1, 1, 0, [], []
    return FrameGroup(
        group_type=group_type,
        pattern_width=pw,
        pattern_height=ph,
        pattern_depth=pd,
        layers=layers,
        sprite_id_count=sid_count,
        sprite_ids=sprite_ids,
        phases=phases,
    )


def parse_appearance(blob: bytes, category: str = "item") -> Appearance:
    appearance_id = first_varint(blob, 1, 0)
    frame_groups = [parse_frame_group(fg) for fg in fields_by_number(blob, 2)]

    sprites = [
        val for num, wt, val in iter_fields(blob)
        if num == 7 and wt == 2 and val.startswith(PNG_SIGNATURE)
    ]

    # Distribui os sprites embutidos entre os frame groups, na ordem em que
    # aparecem, de acordo com a quantidade de quadros que cada grupo espera.
    cursor = 0
    for fg in frame_groups:
        expected = fg.sprite_id_count or len(sprites)
        fg.sprites = sprites[cursor:cursor + expected]
        cursor += len(fg.sprites)
    if not frame_groups and sprites:
        frame_groups.append(FrameGroup(0, 1, 1, 1, 1, len(sprites), [], [], sprites))

    flags_blobs = fields_by_number(blob, 3)
    flags = parse_appearance_flags(flags_blobs[0], iter_fields, first_varint) if flags_blobs else AppearanceFlags()

    name = ""
    name_blobs = fields_by_number(blob, 4)
    if name_blobs:
        name = name_blobs[0].decode("utf-8", errors="replace")

    return Appearance(
        appearance_id=appearance_id,
        category=category,
        frame_groups=frame_groups,
        all_sprites=sprites,
        flags=flags,
        name=name,
    )


def parse_aec_file(data: bytes) -> list[Appearance]:
    appearances = []
    for num, wt, val in iter_fields(data):
        if wt == 2 and (val.startswith(PNG_SIGNATURE) is False):
            # Heuristica: mensagens Appearance nunca comecam com assinatura PNG
            category = CATEGORY_BY_ROOT_FIELD.get(num, "item")
            try:
                app = parse_appearance(val, category)
            except Exception:
                continue
            if app.frame_groups or app.all_sprites:
                appearances.append(app)
    return appearances


# ---------------------------------------------------------------------------
# Exportacao (PNG individuais, spritesheet, GIF animado)
# ---------------------------------------------------------------------------

def export_appearance(
    app: Appearance,
    out_dir: Path,
    obd_version: int = 3,
    client_version: int = 1098,
) -> None:
    app_dir = out_dir / f"appearance_{app.appearance_id}"
    sprites_dir = app_dir / "sprites"
    sprites_dir.mkdir(parents=True, exist_ok=True)

    metadata = {"appearance_id": app.appearance_id, "category": app.category, "frame_groups": []}

    for gi, fg in enumerate(app.frame_groups):
        images = [Image.open(io.BytesIO(p)).convert("RGBA") for p in fg.sprites]
        for i, img in enumerate(images):
            img.save(sprites_dir / f"group{gi}_frame{i:03d}.png")

        group_meta = {
            "group_type": fg.group_type,
            "pattern_width": fg.pattern_width,
            "pattern_height": fg.pattern_height,
            "pattern_depth": fg.pattern_depth,
            "layers": fg.layers,
            "block_size": fg.block_size,
            "sprite_count": len(fg.sprites),
            "frame_count": fg.frame_count,
            "durations_ms": [p.duration_ms for p in fg.phases],
        }
        metadata["frame_groups"].append(group_meta)

        if not images:
            continue

        # Spritesheet horizontal simples com todos os sprites crus do grupo
        w, h = images[0].size
        sheet = Image.new("RGBA", (w * len(images), h), (0, 0, 0, 0))
        for i, img in enumerate(images):
            sheet.paste(img, (i * w, 0))
        sheet.save(app_dir / f"spritesheet_group{gi}.png")

        # GIF animado
        block = fg.block_size
        anim_frames = images[::block] if block > 1 else images
        durations = fg.phases[:len(anim_frames)]
        if durations:
            frame_durations = [p.duration_ms for p in durations]
            # completa com o ultimo valor caso faltem durações
            while len(frame_durations) < len(anim_frames):
                frame_durations.append(frame_durations[-1])
        else:
            frame_durations = [100] * len(anim_frames)

        if anim_frames:
            anim_frames[0].save(
                app_dir / f"animation_group{gi}.gif",
                save_all=True,
                append_images=anim_frames[1:],
                duration=frame_durations,
                loop=0,
                disposal=2,
                transparency=0,
            )

        if block > 1:
            (app_dir / f"README_group{gi}.txt").write_text(
                "Este frame group tem pattern_width x pattern_height x pattern_depth x layers "
                f"= {block} sprite(s) por quadro logico (ex.: direcoes/camadas de outfit).\n"
                "Os PNGs individuais em 'sprites/' contem todas as combinacoes cruas.\n"
                "O GIF gerado usa apenas o primeiro sprite de cada bloco como preview e "
                "NAO compoe corretamente camadas de outfit (base + mascara de cor + addons).\n",
                encoding="utf-8",
            )

    (app_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    export_obd(app, app_dir, obd_version, client_version)


def export_obd(app: Appearance, app_dir: Path, obd_version: int, client_version: int) -> None:
    """Gera <app_dir>/appearance_<id>.obd a partir dos frame groups ja' extraidos,
    incluindo as propriedades reais do item (campo 3 "flags" da Appearance)."""
    groups_with_sprites = [fg for fg in app.frame_groups if fg.sprites]
    if not groups_with_sprites:
        return

    if obd_version in (1, 2) and len(groups_with_sprites) > 1:
        print(
            f"  aviso: appearance {app.appearance_id} tem {len(groups_with_sprites)} "
            f"frame group(s); OBD v{obd_version} suporta apenas 1, usando o primeiro."
        )

    fg_inputs = [
        FrameGroupInput(
            group_type=fg.group_type,
            pattern_x=fg.pattern_width,
            pattern_y=fg.pattern_height,
            pattern_z=fg.pattern_depth,
            layers=fg.layers,
            frames=fg.frame_count,
            durations_ms=[(p.duration_min, p.duration_max) for p in fg.phases],
            sprite_ids=fg.sprite_ids,
            sprite_pixels=fg.sprites,
        )
        for fg in groups_with_sprites
    ]

    try:
        obd_bytes = encode_obd(
            app.category, client_version, fg_inputs, obd_version,
            flags=app.flags, market_name=app.name,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  aviso: falha ao gerar .obd para appearance {app.appearance_id}: {exc}")
        return

    (app_dir / f"appearance_{app.appearance_id}.obd").write_bytes(obd_bytes)


def extract(
    aec_path: Path,
    out_dir: Path,
    obd_version: int = 3,
    client_version: int = 1098,
) -> list[Appearance]:
    data = aec_path.read_bytes()
    appearances = parse_aec_file(data)
    out_dir.mkdir(parents=True, exist_ok=True)
    for app in appearances:
        export_appearance(app, out_dir, obd_version, client_version)
    return appearances


# ---------------------------------------------------------------------------
# CLI / GUI
# ---------------------------------------------------------------------------

def run_cli(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(add_help=True, description=__doc__.splitlines()[1])
    parser.add_argument("aec_path", type=Path)
    parser.add_argument("out_dir", type=Path, nargs="?")
    parser.add_argument(
        "--obd-version", type=int, choices=(1, 2, 3), default=3,
        help="Versao do .obd gerado para cada appearance (padrao: 3).",
    )
    parser.add_argument(
        "--client-version", type=int, default=1098,
        help="Client version gravada no cabecalho do .obd (padrao: 1098).",
    )
    args = parser.parse_args(argv[1:])

    aec_path: Path = args.aec_path
    base_dir: Path = args.out_dir or aec_path.parent / "extracted"
    out_dir = base_dir / aec_path.stem

    if not aec_path.exists():
        print(f"Arquivo nao encontrado: {aec_path}")
        return 1

    appearances = extract(aec_path, out_dir, args.obd_version, args.client_version)

    total_sprites = sum(len(a.all_sprites) for a in appearances)
    print(f"Encontradas {len(appearances)} appearance(s), {total_sprites} sprite(s) no total.")
    for app in appearances:
        for gi, fg in enumerate(app.frame_groups):
            print(
                f"  appearance {app.appearance_id} ({app.category}) / group {gi}: "
                f"{len(fg.sprites)} sprite(s), {fg.frame_count} quadro(s) logico(s), "
                f"pattern={fg.pattern_width}x{fg.pattern_height}x{fg.pattern_depth} "
                f"layers={fg.layers}"
            )
    print(f"Arquivos salvos em: {out_dir.resolve()}")
    return 0


def run_gui() -> int:
    import tkinter as tk
    from tkinter import filedialog, messagebox

    def selecionar_arquivo():
        arquivo = filedialog.askopenfilename(
            title="Selecione o arquivo .aec",
            filetypes=[("Arquivo AEC", "*.aec"), ("Todos os arquivos", "*.*")],
        )
        if not arquivo:
            return

        destino = filedialog.askdirectory(title="Selecione a pasta de saida")
        if not destino:
            return

        arquivo_path = Path(arquivo)
        out_dir = Path(destino) / arquivo_path.stem

        try:
            appearances = extract(arquivo_path, out_dir)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Erro", f"Falha ao processar o arquivo:\n{exc}")
            return

        total_sprites = sum(len(a.all_sprites) for a in appearances)
        messagebox.showinfo(
            "Concluido",
            f"{len(appearances)} appearance(s) e {total_sprites} sprite(s) extraidos!\n\n"
            f"PNGs, spritesheets e GIFs salvos em:\n{out_dir}",
        )

    root = tk.Tk()
    root.title("Extrator de Sprites .AEC (Tibia)")
    root.geometry("380x140")
    root.resizable(False, False)

    tk.Label(
        root,
        text="Extrator de sprites de arquivos .AEC\n(PNG individuais + spritesheet + GIF animado)",
        font=("Segoe UI", 10, "bold"),
        justify="center",
    ).pack(pady=10)

    tk.Button(
        root,
        text="Selecionar arquivo .AEC",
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
