# Mifjpn Faction Mob 3D Weapons PBR — Bedrock Edition

![Bedrock](https://img.shields.io/badge/Bedrock_%26_Pocket-26.0%2B-0078D4?style=flat-square)
![Engine](https://img.shields.io/badge/min__engine__version-1.26.0-1f6feb?style=flat-square)
![MobWeapons](https://img.shields.io/badge/Mob_Exclusive_3D-15_Faction_Weapons_%2B_Charms-d97706?style=flat-square)
![Pipeline](https://img.shields.io/badge/RenderDragon-Vibrant_Visuals_PBR-8957e5?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-2ea043?style=flat-square)

Procedural **Mob-Exclusive 3D Faction Weapons (Cutlass, Crescent Battleaxe, Anchor-Axe, Vex Soul-Dagger, Obsidian Cleaver, 26.x Glaives, Faction Bows & Crossbows) with Dangling Charms & PBR (`Mifjpn-Mob-Weapon-Bedrock.mcpack`)** engineered from scratch for **Minecraft Bedrock & Pocket Edition 26.0+** (`min_engine_version: 1.26.0`, RenderDragon / Vibrant Visuals).

外部画像や第三者アセットを使用せず、**`query.is_owner_identifier_any(...)` によってプレイヤー側の武器（`Mifjpn-3D-Tools` 等）と競合せず Mob が装備したときだけ陣営別の本格 3D 鍛造武器に切り替わる 9系統・全15バリエーションの PBR アセット** と、非戦闘時のゆるい持ち歩き揺れ＆柄尻チャームの振り子アニメーションを `NumPy` + `Pillow` から自動合成するパック（MITライセンス）です。

---

## Key Features / 技術仕様

* **Player-Safe Conditional Mob Attachables (`query.is_owner_identifier_any`)**
  * Scoped exclusively to Mobs (`skeleton`, `stray`, `bogged`, `wither_skeleton`, `piglin`, `piglin_brute`, `zombified_piglin`, `pillager`, `vindicator`, `vex`, `zombie`, `husk`, `drowned`), leaving the player's own 3D tools and bows untouched.
* **15 Crisp Forged Faction Profiles + Relaxed Idle Swagger & Swinging Tassel Charms**
  * Well-proportioned blades, fullers, crossguards, and flexing bow limbs paired with a laid-back idle wrist bounce and dangling pommel/bow-tip charms (`charm_tassel`) that snap cleanly into combat poise when attacking or drawing.

---

## License

MIT License