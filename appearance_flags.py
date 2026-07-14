"""
Parser do campo 3 (AppearanceFlags) das mensagens "Appearance" do appearances.proto.

Schema de referencia (proto2, pacote tibia.protobuf.appearances), reconstruido
a partir de arquivos .proto publicos extraidos do cliente Tibia 12+:

    message AppearanceFlags {
        AppearanceFlagBank bank = 1;
        bool clip = 2;
        bool bottom = 3;
        bool top = 4;
        bool container = 5;
        bool cumulative = 6;
        bool usable = 7;
        bool forceuse = 8;
        bool multiuse = 9;
        AppearanceFlagWrite write = 10;
        AppearanceFlagWriteOnce write_once = 11;
        bool liquidpool = 12;
        bool unpass = 13;
        bool unmove = 14;
        bool unsight = 15;
        bool avoid = 16;
        bool no_movement_animation = 17;
        bool take = 18;
        bool liquidcontainer = 19;
        bool hang = 20;
        AppearanceFlagHook hook = 21;
        bool rotate = 22;
        AppearanceFlagLight light = 23;
        bool dont_hide = 24;
        bool translucent = 25;
        AppearanceFlagShift shift = 26;
        AppearanceFlagHeight height = 27;
        bool lying_object = 28;
        bool animate_always = 29;
        AppearanceFlagAutomap automap = 30;
        AppearanceFlagLenshelp lenshelp = 31;
        bool fullbank = 32;
        bool ignore_look = 33;
        AppearanceFlagClothes clothes = 34;
        AppearanceFlagDefaultAction default_action = 35;
        AppearanceFlagMarket market = 36;
        bool wrap = 37;
        bool unwrap = 38;
        bool topeffect = 39;
        ... (npcsaledata, changedtoexpire, corpse, player_corpse, cyclopediaitem:
             sem equivalente no formato .obd classico, ignorados aqui)
    }

    AppearanceFlagBank { uint32 waypoints = 1; }
    AppearanceFlagWrite { uint32 max_text_length = 1; }
    AppearanceFlagWriteOnce { uint32 max_text_length_once = 1; }
    AppearanceFlagLight { uint32 brightness = 1; uint32 color = 2; }
    AppearanceFlagShift { uint32 x = 1; uint32 y = 2; }
    AppearanceFlagHeight { uint32 elevation = 1; }
    AppearanceFlagHook { HOOK_TYPE direction = 1; }        # 1=SOUTH, 2=EAST
    AppearanceFlagClothes { uint32 slot = 1; }
    AppearanceFlagDefaultAction { PLAYER_ACTION action = 1; }
    AppearanceFlagMarket {
        ITEM_CATEGORY category = 1;
        uint32 trade_as_object_id = 2;
        uint32 show_as_object_id = 3;
        repeated PLAYER_PROFESSION restrict_to_profession = 5;  # -1=ANY,1..4=classes
        uint32 minimum_level = 6;
    }
    AppearanceFlagAutomap { uint32 color = 1; }
    AppearanceFlagLenshelp { uint32 id = 1; }

Este modulo extrai esses campos para uma dataclass simples e converte para os
mesmos nomes/formatos de flag usados pelo formato OBD classico (ver
obd_writer.py), permitindo escrever um .obd com as propriedades reais do item
em vez de uma lista de propriedades vazia.
"""

from __future__ import annotations

from dataclasses import dataclass


def _to_signed32(v: int) -> int:
    """Corrige varints de enums/int32 negativos (ex.: PLAYER_PROFESSION_ANY = -1),
    que o protobuf codifica em 10 bytes com sign-extension para 64 bits."""
    if v >= 1 << 63:
        v -= 1 << 64
    if v >= 1 << 31:
        v -= 1 << 32
    return v


@dataclass
class AppearanceFlags:
    is_ground: bool = False
    ground_speed: int = 0
    is_ground_border: bool = False
    is_on_bottom: bool = False
    is_on_top: bool = False
    is_container: bool = False
    stackable: bool = False
    usable: bool = False
    force_use: bool = False
    multi_use: bool = False
    writable: bool = False
    max_text_length: int = 0
    writable_once: bool = False
    max_text_length_once: int = 0
    is_fluid_pool: bool = False
    is_unpassable: bool = False
    is_unmoveable: bool = False
    block_missile: bool = False
    block_pathfind: bool = False
    no_move_animation: bool = False
    pickupable: bool = False
    is_fluid_container: bool = False
    hangable: bool = False
    hook_south: bool = False
    hook_east: bool = False
    rotatable: bool = False
    has_light: bool = False
    light_level: int = 0
    light_color: int = 0
    dont_hide: bool = False
    is_translucent: bool = False
    has_offset: bool = False
    offset_x: int = 0
    offset_y: int = 0
    has_elevation: bool = False
    elevation: int = 0
    is_lying_object: bool = False
    animate_always: bool = False
    mini_map: bool = False
    mini_map_color: int = 0
    is_lens_help: bool = False
    lens_help: int = 0
    is_full_ground: bool = False
    ignore_look: bool = False
    cloth: bool = False
    cloth_slot: int = 0
    is_market_item: bool = False
    market_category: int = 0
    market_trade_as: int = 0
    market_show_as: int = 0
    market_restrict_profession: int = 0  # bitmask: 1=knight,2=paladin,4=sorcerer,8=druid
    market_restrict_level: int = 0
    has_default_action: bool = False
    default_action: int = 0
    wrappable: bool = False
    unwrappable: bool = False
    top_effect: bool = False


def parse_appearance_flags(blob: bytes, iter_fields, first_varint) -> AppearanceFlags:
    """Recebe as funcoes genericas de leitura protobuf de aec_extractor.py
    (iter_fields, first_varint) para nao duplicar o parser de wire format."""
    f = AppearanceFlags()

    for num, wt, val in iter_fields(blob):
        if num == 1 and wt == 2:
            f.is_ground = True
            f.ground_speed = first_varint(val, 1, 0)
        elif num == 2 and wt == 0:
            f.is_ground_border = bool(val)
        elif num == 3 and wt == 0:
            f.is_on_bottom = bool(val)
        elif num == 4 and wt == 0:
            f.is_on_top = bool(val)
        elif num == 5 and wt == 0:
            f.is_container = bool(val)
        elif num == 6 and wt == 0:
            f.stackable = bool(val)
        elif num == 7 and wt == 0:
            f.usable = bool(val)
        elif num == 8 and wt == 0:
            f.force_use = bool(val)
        elif num == 9 and wt == 0:
            f.multi_use = bool(val)
        elif num == 10 and wt == 2:
            f.writable = True
            f.max_text_length = first_varint(val, 1, 0)
        elif num == 11 and wt == 2:
            f.writable_once = True
            f.max_text_length_once = first_varint(val, 1, 0)
        elif num == 12 and wt == 0:
            f.is_fluid_pool = bool(val)
        elif num == 13 and wt == 0:
            f.is_unpassable = bool(val)
        elif num == 14 and wt == 0:
            f.is_unmoveable = bool(val)
        elif num == 15 and wt == 0:
            f.block_missile = bool(val)
        elif num == 16 and wt == 0:
            f.block_pathfind = bool(val)
        elif num == 17 and wt == 0:
            f.no_move_animation = bool(val)
        elif num == 18 and wt == 0:
            f.pickupable = bool(val)
        elif num == 19 and wt == 0:
            f.is_fluid_container = bool(val)
        elif num == 20 and wt == 0:
            f.hangable = bool(val)
        elif num == 21 and wt == 2:
            direction = first_varint(val, 1, 1)
            f.hook_south = direction == 1
            f.hook_east = direction == 2
        elif num == 22 and wt == 0:
            f.rotatable = bool(val)
        elif num == 23 and wt == 2:
            f.has_light = True
            f.light_level = first_varint(val, 1, 0)
            f.light_color = first_varint(val, 2, 0)
        elif num == 24 and wt == 0:
            f.dont_hide = bool(val)
        elif num == 25 and wt == 0:
            f.is_translucent = bool(val)
        elif num == 26 and wt == 2:
            f.has_offset = True
            f.offset_x = first_varint(val, 1, 0)
            f.offset_y = first_varint(val, 2, 0)
        elif num == 27 and wt == 2:
            f.has_elevation = True
            f.elevation = first_varint(val, 1, 0)
        elif num == 28 and wt == 0:
            f.is_lying_object = bool(val)
        elif num == 29 and wt == 0:
            f.animate_always = bool(val)
        elif num == 30 and wt == 2:
            f.mini_map = True
            f.mini_map_color = first_varint(val, 1, 0)
        elif num == 31 and wt == 2:
            f.is_lens_help = True
            f.lens_help = first_varint(val, 1, 0)
        elif num == 32 and wt == 0:
            f.is_full_ground = bool(val)
        elif num == 33 and wt == 0:
            f.ignore_look = bool(val)
        elif num == 34 and wt == 2:
            f.cloth = True
            f.cloth_slot = first_varint(val, 1, 0)
        elif num == 35 and wt == 2:
            f.has_default_action = True
            f.default_action = first_varint(val, 1, 0)
        elif num == 36 and wt == 2:
            f.is_market_item = True
            f.market_category = first_varint(val, 1, 0)
            f.market_trade_as = first_varint(val, 2, 0)
            f.market_show_as = first_varint(val, 3, 0)
            mask = 0
            for pnum, pwt, pval in iter_fields(val):
                if pnum == 5 and pwt == 0:
                    profession = _to_signed32(pval)
                    if 1 <= profession <= 4:
                        mask |= 1 << (profession - 1)
            f.market_restrict_profession = mask
            f.market_restrict_level = first_varint(val, 6, 0)
        elif num == 37 and wt == 0:
            f.wrappable = bool(val)
        elif num == 38 and wt == 0:
            f.unwrappable = bool(val)
        elif num == 39 and wt == 0:
            f.top_effect = bool(val)

    return f
