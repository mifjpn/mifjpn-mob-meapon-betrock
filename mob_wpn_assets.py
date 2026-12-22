from pathlib import Path
import numpy as np
from PIL import Image

from mob_wpn_solver import fbm_2d, height_to_normal_dx, save_pbr_triplet, write_json_nobom

MOB_WEAPON_PALETTES = [
    ("vex_soul_dagger",         (0.58, 0.88, 0.98), (0.34, 0.44, 0.56), (0.20, 0.24, 0.32), (0.42, 0.98, 1.00), 210, 225, 225,  30, 101),
    ("undead_grave_bane",       (0.64, 0.68, 0.74), (0.72, 0.58, 0.28), (0.36, 0.23, 0.14), (0.44, 0.86, 0.62), 238, 240, 130,  46, 127),
    ("piglin_bastion_cutlass",  (0.98, 0.78, 0.22), (0.68, 0.22, 0.18), (0.38, 0.16, 0.14), (1.00, 0.86, 0.34), 246, 180,  85,  28, 151),
    ("wither_obsidian_cleaver", (0.22, 0.20, 0.24), (0.36, 0.33, 0.30), (0.74, 0.70, 0.62), (0.98, 0.46, 0.14), 140, 110, 195,  64, 179),
    ("vindicator_crescent_axe", (0.68, 0.72, 0.78), (0.28, 0.30, 0.35), (0.34, 0.22, 0.13), (0.16, 0.88, 0.46), 240, 232, 165,  40, 211),
    ("drowned_anchor_axe",      (0.36, 0.62, 0.56), (0.58, 0.42, 0.28), (0.26, 0.34, 0.28), (0.34, 0.94, 0.88), 185, 195, 210,  78, 239),
    ("brute_firebrand_axe",     (0.98, 0.76, 0.20), (0.26, 0.18, 0.18), (0.32, 0.15, 0.13), (1.00, 0.56, 0.14), 246, 215, 235,  30, 269),
    ("mob_iron_glaive",         (0.72, 0.76, 0.82), (0.32, 0.35, 0.40), (0.40, 0.26, 0.16), (0.22, 0.86, 0.52), 240, 230, 150,  38, 293),
    ("mob_golden_glaive",       (0.98, 0.80, 0.24), (0.64, 0.20, 0.18), (0.34, 0.16, 0.14), (1.00, 0.84, 0.30), 246, 195, 120,  28, 317),
    ("skeleton_hunter_bow",     (0.86, 0.83, 0.75), (0.48, 0.34, 0.22), (0.38, 0.25, 0.16), (0.94, 0.90, 0.80),  30,  40,  40, 132, 347),
    ("stray_nocturnal_bow",     (0.62, 0.84, 0.96), (0.34, 0.44, 0.56), (0.24, 0.30, 0.38), (0.58, 0.96, 1.00), 190, 220, 210,  36, 379),
    ("bogged_trick_bow",        (0.44, 0.56, 0.28), (0.52, 0.36, 0.22), (0.34, 0.26, 0.16), (0.92, 0.36, 0.26),   0,   0, 160, 162, 409),
    ("wither_red_bow",          (0.32, 0.16, 0.18), (0.68, 0.22, 0.16), (0.22, 0.18, 0.18), (1.00, 0.48, 0.14), 160, 215, 220,  58, 439),
    ("pillager_siege_crossbow", (0.66, 0.70, 0.76), (0.32, 0.22, 0.15), (0.24, 0.16, 0.11), (0.16, 0.90, 0.48), 238,  40, 175,  42, 467),
    ("piglin_tusk_crossbow",    (0.96, 0.76, 0.22), (0.48, 0.18, 0.16), (0.88, 0.84, 0.74), (1.00, 0.62, 0.18), 245,  30, 195,  30, 499),
]


def synthesize_mob_weapon_atlas(out_dir: Path, stem: str, blade_c, guard_c, grip_c, charm_c, bm: int, gm: int, cem: int, br_val: int, seed: int):
    s = 64
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), indexing="ij")

    tl = (xx < 0.5) & (yy < 0.5)
    tr = (xx >= 0.5) & (yy < 0.5)
    bl = (xx < 0.5) & (yy >= 0.5)
    br = (xx >= 0.5) & (yy >= 0.5)

    n_metal = fbm_2d(xx * 24.0, yy * 10.0, octaves=4, seed=seed)
    n_grip = fbm_2d(xx * 12.0, yy * 28.0, octaves=4, seed=seed + 31)

    bx = np.abs((xx - 0.25) * 4.0)
    bevel = 0.82 + 0.28 * np.clip(bx, 0.0, 1.0)
    bc = np.array(blade_c, dtype=np.float32) * (0.80 + 0.28 * n_metal[..., None]) * bevel[..., None]
    gc = np.array(guard_c, dtype=np.float32) * (0.80 + 0.32 * n_metal[..., None])

    wraps = 0.86 + 0.20 * np.sin(yy * np.pi * 24.0)
    hc = np.array(grip_c, dtype=np.float32) * (0.80 + 0.26 * n_grip[..., None]) * wraps[..., None]
    cc = np.array(charm_c, dtype=np.float32) * (0.86 + 0.22 * n_metal[..., None])

    rgb = np.zeros((s, s, 3), dtype=np.float32)
    rgb = np.where(tl[..., None], np.clip(bc, 0.0, 1.0), rgb)
    rgb = np.where(tr[..., None], np.clip(gc, 0.0, 1.0), rgb)
    rgb = np.where(bl[..., None], np.clip(hc, 0.0, 1.0), rgb)
    rgb = np.where(br[..., None], np.clip(cc, 0.0, 1.0), rgb)

    h = np.where(tl, 0.54 + bx * 0.18 + n_metal * 0.08, np.where(tr, 0.68 + n_metal * 0.10, np.where(bl, 0.46 + wraps * 0.12, 0.76)))
    m_u8 = np.where(tl, float(bm), np.where(tr, float(gm), np.where(br, 120.0, 0.0))).astype(np.uint8)
    e_u8 = np.where(br, float(cem), np.where(tl & (cem >= 210), float(cem // 3), 0.0)).astype(np.uint8)
    r_u8 = np.where(tl, float(br_val), np.where(tr, 54.0, np.where(br, 26.0, 168.0))).astype(np.uint8)

    rgba = np.concatenate([np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8), np.full((s, s, 1), 255, dtype=np.uint8)], axis=-1)
    norm = height_to_normal_dx(h, strength=3.6)
    mer = np.stack([m_u8, e_u8, r_u8, np.full((s, s), 255, dtype=np.uint8)], axis=-1)
    save_pbr_triplet(out_dir, stem, rgba, norm, mer)


def build_mob_weapon_geometries_and_animations(pack_root: Path):
    models_dir = pack_root / "models" / "entity"
    anim_dir = pack_root / "animations"
    rc_dir = pack_root / "render_controllers"
    att_dir = pack_root / "attachables"
    ent_tex_dir = pack_root / "textures" / "entity" / "mifjpn_mob_weapons"

    for spec in MOB_WEAPON_PALETTES:
        synthesize_mob_weapon_atlas(ent_tex_dir, *spec)

    def _write_geo(fname: str, geo_id: str, extra_bones):
        bones = [
            {"name": "root_item", "pivot": [0.0, 0.0, 0.0], "binding": "q.item_slot_to_bone_name(c.item_slot)"},
            {"name": "weapon_pose", "parent": "root_item", "pivot": [0.0, 0.0, 0.0]}
        ] + extra_bones
        write_json_nobom(models_dir / fname, {
            "format_version": "1.12.0",
            "minecraft:geometry": [{
                "description": {
                    "identifier": geo_id,
                    "texture_width": 64,
                    "texture_height": 64,
                    "visible_bounds_width": 3,
                    "visible_bounds_height": 3,
                    "visible_bounds_offset": [0, 0.5, 0]
                },
                "bones": bones
            }]
        })

    _write_geo("mifjpn_mob_cutlass.geo.json", "geometry.mifjpn.mob_cutlass", [
        {"name": "hilt", "parent": "weapon_pose", "pivot": [0, 0, 0], "cubes": [
            {"origin": [-0.55, -3.6, -0.65], "size": [1.1, 4.4, 1.3],  "uv": [0, 32]},
            {"origin": [-0.85, -4.5, -0.95], "size": [1.7, 1.1, 1.9],  "uv": [32, 0]},
            {"origin": [-0.75,  0.6, -2.5],  "size": [1.5, 0.9, 4.8],  "uv": [32, 0]},
            {"origin": [-0.5,  -3.4, -2.4],  "size": [1.0, 4.1, 0.65], "uv": [32, 0]},
            {"origin": [-0.45,  1.5, -1.0],  "size": [0.9, 9.2, 2.2],  "uv": [0, 0]},
            {"origin": [-0.4,  10.5, -1.55], "size": [0.8, 4.4, 2.1],  "uv": [0, 0]},
            {"origin": [-0.35, 14.7, -1.85], "size": [0.7, 2.2, 1.4],  "uv": [0, 0]}
        ]},
        {"name": "charm_tassel", "parent": "hilt", "pivot": [0.0, -4.4, 0.5], "cubes": [
            {"origin": [-0.35, -6.5, 0.15], "size": [0.7, 2.2, 0.7], "uv": [32, 32]}
        ]}
    ])

    _write_geo("mifjpn_mob_dagger.geo.json", "geometry.mifjpn.mob_dagger", [
        {"name": "hilt", "parent": "weapon_pose", "pivot": [0, 0, 0], "cubes": [
            {"origin": [-0.5,  -3.0, -0.55], "size": [1.0, 3.6, 1.1], "uv": [0, 32]},
            {"origin": [-0.7,   0.5, -2.1],  "size": [1.4, 0.8, 4.2], "uv": [32, 0]},
            {"origin": [-0.4,   1.3, -0.95], "size": [0.8, 6.2, 1.9], "uv": [0, 0]},
            {"origin": [-0.35,  7.3, -0.65], "size": [0.7, 3.4, 1.3], "uv": [0, 0]}
        ]},
        {"name": "charm_tassel", "parent": "hilt", "pivot": [0.0, -2.9, 0.0], "cubes": [
            {"origin": [-0.4, -5.0, -0.4], "size": [0.8, 2.1, 0.8], "uv": [32, 32]}
        ]}
    ])

    _write_geo("mifjpn_mob_broadsword.geo.json", "geometry.mifjpn.mob_broadsword", [
        {"name": "hilt", "parent": "weapon_pose", "pivot": [0, 0, 0], "cubes": [
            {"origin": [-0.55, -3.8, -0.65], "size": [1.1,  4.5,  1.3], "uv": [0, 32]},
            {"origin": [-0.9,  -4.8, -1.0],  "size": [1.8,  1.2,  2.0], "uv": [32, 0]},
            {"origin": [-0.8,   0.6, -2.9],  "size": [1.6,  1.0,  5.8], "uv": [32, 0]},
            {"origin": [-0.48,  1.6, -1.35], "size": [0.96, 11.8, 2.7], "uv": [0, 0]},
            {"origin": [-0.4,  13.3, -0.9],  "size": [0.8,  2.8,  1.8], "uv": [0, 0]}
        ]},
        {"name": "charm_tassel", "parent": "hilt", "pivot": [0.0, -4.7, 0.0], "cubes": [
            {"origin": [-0.4, -7.0, -0.4], "size": [0.8, 2.4, 0.8], "uv": [32, 32]}
        ]}
    ])

    _write_geo("mifjpn_mob_battleaxe.geo.json", "geometry.mifjpn.mob_battleaxe", [
        {"name": "haft", "parent": "weapon_pose", "pivot": [0, 0, 0], "cubes": [
            {"origin": [-0.55, -4.5, -0.55], "size": [1.1, 18.2, 1.1], "uv": [0, 32]},
            {"origin": [-0.8,   8.8, -1.0],  "size": [1.6,  3.8, 2.0], "uv": [32, 0]},
            {"origin": [-0.45,  7.2, -4.2],  "size": [0.9,  6.4, 3.4], "uv": [0, 0]},
            {"origin": [-0.45,  9.0,  0.9],  "size": [0.9,  3.6, 2.2], "uv": [0, 0]},
            {"origin": [-0.6,  13.5, -0.6],  "size": [1.2,  1.8, 1.2], "uv": [32, 0]}
        ]},
        {"name": "charm_tassel", "parent": "haft", "pivot": [0.0, -4.4, 0.0], "cubes": [
            {"origin": [-0.4, -6.8, -0.4], "size": [0.8, 2.4, 0.8], "uv": [32, 32]}
        ]}
    ])

    _write_geo("mifjpn_mob_anchor_axe.geo.json", "geometry.mifjpn.mob_anchor_axe", [
        {"name": "haft", "parent": "weapon_pose", "pivot": [0, 0, 0], "cubes": [
            {"origin": [-0.6, -4.5, -0.6], "size": [1.2, 17.5, 1.2], "uv": [0, 32]},
            {"origin": [-0.8,  9.5, -2.6], "size": [1.6,  1.2, 5.2], "uv": [32, 0]},
            {"origin": [-0.5,  7.6, -4.2], "size": [1.0,  4.6, 2.0], "uv": [0, 0]},
            {"origin": [-0.5,  7.6,  2.2], "size": [1.0,  4.6, 2.0], "uv": [0, 0]},
            {"origin": [-0.8, 12.8, -1.1], "size": [1.6,  2.0, 2.2], "uv": [32, 32]}
        ]},
        {"name": "charm_tassel", "parent": "haft", "pivot": [0.0, 9.5, 2.3], "cubes": [
            {"origin": [-0.35, 6.8, 2.0], "size": [0.7, 2.7, 0.7], "uv": [32, 32]}
        ]}
    ])

    _write_geo("mifjpn_mob_glaive.geo.json", "geometry.mifjpn.mob_glaive", [
        {"name": "haft", "parent": "weapon_pose", "pivot": [0, 0, 0], "cubes": [
            {"origin": [-0.5,  -8.0, -0.5], "size": [1.0, 21.0, 1.0], "uv": [0, 32]},
            {"origin": [-0.85, 12.2, -0.9], "size": [1.7,  1.6, 1.8], "uv": [32, 0]},
            {"origin": [-0.4,  13.6, -1.2], "size": [0.8,  7.6, 2.1], "uv": [0, 0]},
            {"origin": [-0.35, 21.0, -0.8], "size": [0.7,  2.8, 1.3], "uv": [0, 0]}
        ]},
        {"name": "charm_tassel", "parent": "haft", "pivot": [0.0, 12.3, 0.8], "cubes": [
            {"origin": [-0.35, 9.2, 0.5], "size": [0.7, 3.1, 0.7], "uv": [32, 32]}
        ]}
    ])

    _write_geo("mifjpn_mob_bow.geo.json", "geometry.mifjpn.mob_bow", [
        {"name": "bow_riser", "parent": "weapon_pose", "pivot": [0, 1.0, 0], "cubes": [
            {"origin": [-0.6,  -2.2, -0.8], "size": [1.2, 6.4, 1.6], "uv": [0, 32]},
            {"origin": [-0.75,  3.8, -1.0], "size": [1.5, 1.0, 2.0], "uv": [32, 0]},
            {"origin": [-0.75, -3.0, -1.0], "size": [1.5, 1.0, 2.0], "uv": [32, 0]}
        ]},
        {"name": "upper_limb", "parent": "bow_riser", "pivot": [0.0, 4.4, -0.2], "rotation": [-18.0, 0.0, 0.0], "cubes": [
            {"origin": [-0.5, 4.3, -0.7], "size": [1.0, 6.8, 1.3], "uv": [0, 0]}
        ]},
        {"name": "lower_limb", "parent": "bow_riser", "pivot": [0.0, -2.6, -0.2], "rotation": [18.0, 0.0, 0.0], "cubes": [
            {"origin": [-0.5, -9.1, -0.7], "size": [1.0, 6.8, 1.3], "uv": [0, 0]}
        ]},
        {"name": "bow_string", "parent": "bow_riser", "pivot": [0.0, 1.0, 2.2], "cubes": [
            {"origin": [-0.15, -7.8, 1.9], "size": [0.3, 17.6, 0.3], "uv": [32, 32]}
        ]},
        {"name": "charm_tassel", "parent": "upper_limb", "pivot": [0.0, 10.8, -0.2], "cubes": [
            {"origin": [-0.4, 8.2, -0.6], "size": [0.8, 2.5, 0.8], "uv": [32, 32]}
        ]}
    ])

    _write_geo("mifjpn_mob_crossbow.geo.json", "geometry.mifjpn.mob_crossbow", [
        {"name": "stock", "parent": "weapon_pose", "pivot": [0, 1.0, 0], "cubes": [
            {"origin": [-0.85, -1.0, -5.5], "size": [1.7,  2.2,  12.6], "uv": [0, 32]},
            {"origin": [-0.7,  -3.6,  1.2], "size": [1.4,  2.8,   2.0], "uv": [32, 0]},
            {"origin": [-6.6,   0.1, -5.2], "size": [13.2, 1.3,   1.6], "uv": [0, 0]},
            {"origin": [-5.8,   0.5, -3.6], "size": [11.6, 0.35,  5.2], "uv": [32, 0]},
            {"origin": [-0.4,   1.2, -4.8], "size": [0.8,  0.8,   7.6], "uv": [32, 32]}
        ]},
        {"name": "charm_tassel", "parent": "stock", "pivot": [0.0, -0.9, -5.2], "cubes": [
            {"origin": [-0.4, -3.3, -5.6], "size": [0.8, 2.4, 0.8], "uv": [32, 32]}
        ]}
    ])

    is_aim = "(q.main_hand_item_use_duration > 0.0 || variable.attack_time > 0.0)"

    write_json_nobom(anim_dir / "mifjpn_mob_weapons.animation.json", {
        "format_version": "1.8.0",
        "animations": {
            "animation.mifjpn.mob_melee.wield": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [0.0, 1.0, -0.6],
                        "rotation": [0.0, 0.0, 0.0],
                        "scale": 0.92
                    },
                    "weapon_pose": {
                        "rotation": [
                            f"{is_aim} ? 0.0 : (math.sin(q.life_time * 115.0) * 4.5 + q.modified_move_speed * math.cos(q.life_time * 280.0) * 7.5)",
                            "0.0",
                            f"{is_aim} ? 0.0 : (math.cos(q.life_time * 95.0) * 3.2)"
                        ]
                    },
                    "charm_tassel": {
                        "rotation": [
                            "12.0 + math.sin(q.life_time * 210.0) * 16.0 + q.modified_move_speed * math.sin(q.life_time * 420.0) * 18.0",
                            "0.0",
                            "math.cos(q.life_time * 175.0) * 12.0"
                        ]
                    }
                }
            },
            "animation.mifjpn.mob_bow.wield": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [0.0, 0.6, -0.8],
                        "rotation": [0.0, 0.0, 0.0],
                        "scale": 0.94
                    },
                    "weapon_pose": {
                        "rotation": [
                            f"{is_aim} ? 0.0 : (math.sin(q.life_time * 110.0) * 4.0)",
                            "0.0",
                            f"{is_aim} ? 0.0 : (math.cos(q.life_time * 90.0) * 3.5)"
                        ]
                    },
                    "upper_limb": {
                        "rotation": [f"-18.0 - ({is_aim} ? 10.0 : 0.0)", "0.0", "0.0"]
                    },
                    "lower_limb": {
                        "rotation": [f"18.0 + ({is_aim} ? 10.0 : 0.0)", "0.0", "0.0"]
                    },
                    "bow_string": {
                        "position": ["0.0", "0.0", f"{is_aim} ? (1.8 + math.sin(q.life_time * 540.0) * 0.15) : 0.0"]
                    },
                    "charm_tassel": {
                        "rotation": [
                            "18.0 + math.sin(q.life_time * 220.0) * 15.0",
                            "0.0",
                            "math.cos(q.life_time * 180.0) * 12.0"
                        ]
                    }
                }
            },
            "animation.mifjpn.mob_crossbow.wield": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [0.0, 0.8, -0.5],
                        "rotation": [0.0, 0.0, 0.0],
                        "scale": 0.90
                    },
                    "weapon_pose": {
                        "rotation": [
                            "math.sin(q.life_time * 105.0) * 3.2",
                            "0.0",
                            "math.cos(q.life_time * 90.0) * 2.6"
                        ]
                    },
                    "charm_tassel": {
                        "rotation": [
                            "10.0 + math.sin(q.life_time * 200.0) * 14.0",
                            "0.0",
                            "math.cos(q.life_time * 165.0) * 11.0"
                        ]
                    }
                }
            }
        }
    })

    write_json_nobom(rc_dir / "mifjpn_mob_weapons.render_controllers.json", {
        "format_version": "1.8.0",
        "render_controllers": {
            "controller.render.mifjpn_mob_single": {
                "geometry": "Geometry.default",
                "materials": [{"*": "variable.is_enchanted ? Material.enchanted : Material.default"}],
                "textures": ["Texture.default", "Texture.enchanted"]
            },
            "controller.render.mifjpn_mob_iron_sword": {
                "geometry": "query.is_owner_identifier_any('minecraft:vex') ? Geometry.vex : Geometry.default",
                "materials": [{"*": "variable.is_enchanted ? Material.enchanted : Material.default"}],
                "textures": [
                    "query.is_owner_identifier_any('minecraft:vex') ? Texture.vex : Texture.default",
                    "Texture.enchanted"
                ]
            },
            "controller.render.mifjpn_mob_iron_axe": {
                "geometry": "query.is_owner_identifier_any('minecraft:drowned') ? Geometry.drowned : Geometry.default",
                "materials": [{"*": "variable.is_enchanted ? Material.enchanted : Material.default"}],
                "textures": [
                    "query.is_owner_identifier_any('minecraft:drowned') ? Texture.drowned : Texture.default",
                    "Texture.enchanted"
                ]
            },
            "controller.render.mifjpn_mob_bow": {
                "geometry": "Geometry.default",
                "materials": [{"*": "variable.is_enchanted ? Material.enchanted : Material.default"}],
                "textures": [
                    "query.is_owner_identifier_any('minecraft:stray') ? Texture.stray : (query.is_owner_identifier_any('minecraft:bogged') ? Texture.bogged : (query.is_owner_identifier_any('minecraft:wither_skeleton') ? Texture.wither : Texture.default))",
                    "Texture.enchanted"
                ]
            },
            "controller.render.mifjpn_mob_crossbow": {
                "geometry": "Geometry.default",
                "materials": [{"*": "variable.is_enchanted ? Material.enchanted : Material.default"}],
                "textures": [
                    "query.is_owner_identifier_any('minecraft:piglin', 'minecraft:piglin_brute', 'minecraft:zombified_piglin') ? Texture.piglin : Texture.default",
                    "Texture.enchanted"
                ]
            }
        }
    })

    tp = "textures/entity/mifjpn_mob_weapons"
    attachable_defs = [
        (
            "mob_iron_sword",
            "minecraft:iron_sword",
            "query.is_owner_identifier_any('minecraft:vex', 'minecraft:zombie', 'minecraft:husk', 'minecraft:drowned', 'minecraft:zombie_villager', 'minecraft:skeleton')",
            {"default": f"{tp}/undead_grave_bane", "vex": f"{tp}/vex_soul_dagger", "enchanted": "textures/misc/enchanted_item_glint"},
            {"default": "geometry.mifjpn.mob_broadsword", "vex": "geometry.mifjpn.mob_dagger"},
            "animation.mifjpn.mob_melee.wield",
            "controller.render.mifjpn_mob_iron_sword"
        ),
        (
            "mob_golden_sword",
            "minecraft:golden_sword",
            "query.is_owner_identifier_any('minecraft:piglin', 'minecraft:zombified_piglin', 'minecraft:piglin_brute', 'minecraft:zombie', 'minecraft:husk')",
            {"default": f"{tp}/piglin_bastion_cutlass", "enchanted": "textures/misc/enchanted_item_glint"},
            {"default": "geometry.mifjpn.mob_cutlass"},
            "animation.mifjpn.mob_melee.wield",
            "controller.render.mifjpn_mob_single"
        ),
        (
            "mob_stone_sword",
            "minecraft:stone_sword",
            "query.is_owner_identifier_any('minecraft:wither_skeleton', 'minecraft:skeleton', 'minecraft:zombie')",
            {"default": f"{tp}/wither_obsidian_cleaver", "enchanted": "textures/misc/enchanted_item_glint"},
            {"default": "geometry.mifjpn.mob_broadsword"},
            "animation.mifjpn.mob_melee.wield",
            "controller.render.mifjpn_mob_single"
        ),
        (
            "mob_iron_axe",
            "minecraft:iron_axe",
            "query.is_owner_identifier_any('minecraft:vindicator', 'minecraft:drowned', 'minecraft:zombie', 'minecraft:husk', 'minecraft:piglin_brute')",
            {"default": f"{tp}/vindicator_crescent_axe", "drowned": f"{tp}/drowned_anchor_axe", "enchanted": "textures/misc/enchanted_item_glint"},
            {"default": "geometry.mifjpn.mob_battleaxe", "drowned": "geometry.mifjpn.mob_anchor_axe"},
            "animation.mifjpn.mob_melee.wield",
            "controller.render.mifjpn_mob_iron_axe"
        ),
        (
            "mob_golden_axe",
            "minecraft:golden_axe",
            "query.is_owner_identifier_any('minecraft:piglin_brute', 'minecraft:piglin', 'minecraft:zombified_piglin')",
            {"default": f"{tp}/brute_firebrand_axe", "enchanted": "textures/misc/enchanted_item_glint"},
            {"default": "geometry.mifjpn.mob_battleaxe"},
            "animation.mifjpn.mob_melee.wield",
            "controller.render.mifjpn_mob_single"
        ),
        (
            "mob_iron_spear",
            "minecraft:iron_spear",
            "!query.is_owner_identifier_any('minecraft:player')",
            {"default": f"{tp}/mob_iron_glaive", "enchanted": "textures/misc/enchanted_item_glint"},
            {"default": "geometry.mifjpn.mob_glaive"},
            "animation.mifjpn.mob_melee.wield",
            "controller.render.mifjpn_mob_single"
        ),
        (
            "mob_golden_spear",
            "minecraft:golden_spear",
            "!query.is_owner_identifier_any('minecraft:player')",
            {"default": f"{tp}/mob_golden_glaive", "enchanted": "textures/misc/enchanted_item_glint"},
            {"default": "geometry.mifjpn.mob_glaive"},
            "animation.mifjpn.mob_melee.wield",
            "controller.render.mifjpn_mob_single"
        ),
        (
            "mob_bow",
            "minecraft:bow",
            "query.is_owner_identifier_any('minecraft:skeleton', 'minecraft:stray', 'minecraft:bogged', 'minecraft:wither_skeleton', 'minecraft:parched', 'minecraft:illusioner')",
            {
                "default": f"{tp}/skeleton_hunter_bow",
                "stray":   f"{tp}/stray_nocturnal_bow",
                "bogged":  f"{tp}/bogged_trick_bow",
                "wither":  f"{tp}/wither_red_bow",
                "enchanted": "textures/misc/enchanted_item_glint"
            },
            {"default": "geometry.mifjpn.mob_bow"},
            "animation.mifjpn.mob_bow.wield",
            "controller.render.mifjpn_mob_bow"
        ),
        (
            "mob_crossbow",
            "minecraft:crossbow",
            "query.is_owner_identifier_any('minecraft:pillager', 'minecraft:piglin', 'minecraft:piglin_brute', 'minecraft:zombified_piglin')",
            {
                "default": f"{tp}/pillager_siege_crossbow",
                "piglin":  f"{tp}/piglin_tusk_crossbow",
                "enchanted": "textures/misc/enchanted_item_glint"
            },
            {"default": "geometry.mifjpn.mob_crossbow"},
            "animation.mifjpn.mob_crossbow.wield",
            "controller.render.mifjpn_mob_crossbow"
        ),
    ]

    for fname, target_item, cond, tex_map, geo_map, anim_id, rc_id in attachable_defs:
        write_json_nobom(att_dir / f"{fname}.attachable.json", {
            "format_version": "1.10.0",
            "minecraft:attachable": {
                "description": {
                    "identifier": f"mifjpn:{fname}",
                    "item": {
                        target_item: cond
                    },
                    "materials": {
                        "default": "entity_alphatest",
                        "enchanted": "entity_alphatest_glint"
                    },
                    "textures": tex_map,
                    "geometry": geo_map,
                    "animations": {
                        "wield": anim_id
                    },
                    "scripts": {
                        "animate": ["wield"]
                    },
                    "render_controllers": [rc_id]
                }
            }
        })


def build_pack_icon(pack_root: Path):
    res = 128
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, res, dtype=np.float32), np.linspace(-1.0, 1.0, res, dtype=np.float32), indexing="ij")
    r = np.sqrt(xx * xx + yy * yy)
    n1 = fbm_2d(xx * 14.0 + 2.0, yy * 14.0 + 1.0, octaves=4, seed=607)

    bg = (
        np.array([0.07, 0.06, 0.10], np.float32) * (1.0 - np.clip(r * 0.54, 0.0, 0.74))[..., None]
        + np.array([0.38, 0.22, 0.14], np.float32) * np.exp(-((xx + 0.20) ** 2 + yy ** 2) * 2.4)[..., None] * 0.56
        + np.array([0.12, 0.36, 0.38], np.float32) * np.exp(-((xx - 0.22) ** 2 + yy ** 2) * 2.4)[..., None] * 0.54
    )
    border = ((np.abs(xx) > 0.92) | (np.abs(yy) > 0.92)) & ((np.abs(xx) < 0.97) & (np.abs(yy) < 0.97))
    bg = np.where(border[..., None], np.array([0.92, 0.74, 0.26], np.float32), bg)

    ax1 = xx * 0.78 + yy * 0.62
    ay1 = -xx * 0.62 + yy * 0.78
    in_haft = (np.abs(ax1) <= 0.055) & (ay1 >= -0.68) & (ay1 <= 0.72)
    in_axeblade = (ax1 >= -0.38) & (ax1 <= -0.04) & (np.abs(ay1 + 0.34) <= (0.28 + (-ax1) * 0.32)) & (((ax1 + 0.44) ** 2 + (ay1 + 0.34) ** 2) >= 0.03)
    in_axeback = (ax1 > 0.04) & (ax1 <= 0.22) & (np.abs(ay1 + 0.34) <= 0.15)
    in_emerald_charm = ((xx - 0.42) ** 2 + (yy - 0.66) ** 2) <= 0.0065

    cx2 = xx * 0.78 - yy * 0.62
    cy2 = xx * 0.62 + yy * 0.78
    curve = 0.08 * np.clip((-cy2) * 1.4, 0.0, 1.0) ** 2
    in_saber = (np.abs(cx2 - curve) <= (0.085 + 0.03 * np.clip(-cy2, 0.0, 0.6))) & (cy2 >= -0.72) & (cy2 <= 0.24)
    in_guard = ((np.abs(cx2) <= 0.24) & (np.abs(cy2 - 0.25) <= 0.048)) | ((cx2 >= 0.12) & (cx2 <= 0.20) & (cy2 >= 0.25) & (cy2 <= 0.56))
    in_grip = (np.abs(cx2) <= 0.055) & (cy2 >= 0.25) & (cy2 <= 0.64)
    in_gold_charm = ((xx + 0.42) ** 2 + (yy - 0.66) ** 2) <= 0.0065

    steel_c = np.array([0.74, 0.78, 0.85], np.float32) * (0.80 + 0.32 * n1[..., None])
    wood_c = np.array([0.42, 0.26, 0.15], np.float32) * (0.80 + 0.30 * n1[..., None])
    gold_c = np.array([0.99, 0.80, 0.22], np.float32) * (0.84 + 0.26 * n1[..., None])
    guard_c = np.array([0.72, 0.22, 0.18], np.float32) * (0.82 + 0.28 * n1[..., None])

    canvas = bg.copy()
    canvas = np.where(in_haft[..., None], np.clip(wood_c, 0.0, 1.0), canvas)
    canvas = np.where((in_axeblade | in_axeback)[..., None], np.clip(steel_c, 0.0, 1.0), canvas)
    canvas = np.where(in_emerald_charm[..., None], np.array([0.22, 0.96, 0.54], np.float32), canvas)
    canvas = np.where(in_grip[..., None], np.clip(wood_c * 0.85, 0.0, 1.0), canvas)
    canvas = np.where(in_saber[..., None], np.clip(gold_c, 0.0, 1.0), canvas)
    canvas = np.where(in_guard[..., None], np.clip(guard_c, 0.0, 1.0), canvas)
    canvas = np.where(in_gold_charm[..., None], np.array([1.00, 0.88, 0.34], np.float32), canvas)

    u8 = np.concatenate([np.clip(np.rint(np.clip(canvas, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8), np.full((res, res, 1), 255, dtype=np.uint8)], axis=-1)
    Image.fromarray(u8).save(pack_root / "pack_icon.png", format="PNG", compress_level=5)