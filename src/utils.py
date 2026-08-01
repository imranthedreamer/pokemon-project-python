"""
UI Components, Custom Styling, Type Palette, and Battle Simulation Engine for PokéStats.
"""

import streamlit as st
import pandas as pd
import numpy as np
import random
from typing import Dict, Any, List


TYPE_COLORS = {
    'normal': '#A8A878',
    'fire': '#F08030',
    'water': '#6890F0',
    'grass': '#78C850',
    'electric': '#F8D030',
    'ice': '#98D8D8',
    'fighting': '#C03028',
    'poison': '#A040A0',
    'ground': '#E0C068',
    'flying': '#A890F0',
    'psychic': '#F85888',
    'bug': '#A8B820',
    'rock': '#B8A038',
    'ghost': '#705898',
    'dragon': '#7038F8',
    'dark': '#705848',
    'steel': '#B8B8D0',
    'fairy': '#EE99AC',
    'unknown': '#68A090'
}


TYPE_EFFECTIVENESS = {
    'fire': {'grass': 2.0, 'ice': 2.0, 'bug': 2.0, 'steel': 2.0, 'water': 0.5, 'fire': 0.5, 'rock': 0.5, 'dragon': 0.5},
    'water': {'fire': 2.0, 'ground': 2.0, 'rock': 2.0, 'water': 0.5, 'grass': 0.5, 'dragon': 0.5},
    'grass': {'water': 2.0, 'ground': 2.0, 'rock': 2.0, 'fire': 0.5, 'grass': 0.5, 'poison': 0.5, 'flying': 0.5, 'bug': 0.5, 'dragon': 0.5, 'steel': 0.5},
    'electric': {'water': 2.0, 'flying': 2.0, 'electric': 0.5, 'grass': 0.5, 'dragon': 0.5, 'ground': 0.0},
    'ice': {'grass': 2.0, 'ground': 2.0, 'flying': 2.0, 'dragon': 2.0, 'fire': 0.5, 'water': 0.5, 'ice': 0.5, 'steel': 0.5},
    'fighting': {'normal': 2.0, 'ice': 2.0, 'rock': 2.0, 'dark': 2.0, 'steel': 2.0, 'poison': 0.5, 'flying': 0.5, 'psychic': 0.5, 'bug': 0.5, 'fairy': 0.5, 'ghost': 0.0},
    'poison': {'grass': 2.0, 'fairy': 2.0, 'poison': 0.5, 'ground': 0.5, 'rock': 0.5, 'ghost': 0.5, 'steel': 0.0},
    'ground': {'fire': 2.0, 'electric': 2.0, 'poison': 2.0, 'rock': 2.0, 'steel': 2.0, 'grass': 0.5, 'bug': 0.5, 'flying': 0.0},
    'flying': {'grass': 2.0, 'fighting': 2.0, 'bug': 2.0, 'electric': 0.5, 'rock': 0.5, 'steel': 0.5},
    'psychic': {'fighting': 2.0, 'poison': 2.0, 'psychic': 0.5, 'steel': 0.5, 'dark': 0.0},
    'bug': {'grass': 2.0, 'psychic': 2.0, 'dark': 2.0, 'fire': 0.5, 'fighting': 0.5, 'poison': 0.5, 'flying': 0.5, 'ghost': 0.5, 'steel': 0.5, 'fairy': 0.5},
    'rock': {'fire': 2.0, 'ice': 2.0, 'flying': 2.0, 'bug': 2.0, 'fighting': 0.5, 'ground': 0.5, 'steel': 0.5},
    'ghost': {'psychic': 2.0, 'ghost': 2.0, 'dark': 0.5, 'normal': 0.0},
    'dragon': {'dragon': 2.0, 'steel': 0.5, 'fairy': 0.0},
    'dark': {'psychic': 2.0, 'ghost': 2.0, 'fighting': 0.5, 'dark': 0.5, 'fairy': 0.5},
    'steel': {'ice': 2.0, 'rock': 2.0, 'fairy': 2.0, 'fire': 0.5, 'water': 0.5, 'electric': 0.5, 'steel': 0.5},
    'fairy': {'fighting': 2.0, 'dragon': 2.0, 'dark': 2.0, 'fire': 0.5, 'poison': 0.5, 'steel': 0.5}
}


def apply_custom_css():
    """
    Inject custom glassmorphic dark theme CSS into Streamlit.
    """
    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800;900&family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Outfit', 'Inter', sans-serif;
    }

    /* Main background & Mesh Gradient */
    .stApp {
        background: radial-gradient(circle at 50% 0%, #171e2e 0%, #0b0e14 70%, #07090e 100%);
        color: #F0F6FC;
    }

    /* Sidebar Glassmorphic Styling */
    section[data-testid="stSidebar"] {
        background: rgba(13, 17, 26, 0.85) !important;
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #38EF7D;
        font-weight: 800;
        letter-spacing: 0.5px;
    }

    /* Custom Streamlit Tabs Styling */
    div[data-baseweb="tab-list"] {
        background: rgba(22, 27, 38, 0.6);
        padding: 8px;
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(16px);
        gap: 6px;
    }
    button[data-baseweb="tab"] {
        border-radius: 10px !important;
        color: #8B949E !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
        padding: 10px 18px !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        border: 1px solid transparent !important;
    }
    button[data-baseweb="tab"]:hover {
        color: #FFFFFF !important;
        background: rgba(255, 255, 255, 0.05) !important;
    }
    button[aria-selected="true"] {
        background: linear-gradient(135deg, rgba(56, 239, 125, 0.18), rgba(17, 153, 142, 0.25)) !important;
        color: #38EF7D !important;
        border: 1px solid rgba(56, 239, 125, 0.4) !important;
        box-shadow: 0 4px 20px rgba(56, 239, 125, 0.25) !important;
    }

    /* Buttons Styling */
    .stButton > button {
        background: linear-gradient(90deg, #FF4E50 0%, #F9D423 100%) !important;
        color: #0b0e14 !important;
        font-weight: 800 !important;
        font-size: 1rem !important;
        border: none !important;
        border-radius: 14px !important;
        padding: 12px 26px !important;
        box-shadow: 0 6px 20px rgba(255, 78, 80, 0.35) !important;
        transition: all 0.3s ease !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .stButton > button:hover {
        transform: translateY(-2px) scale(1.01) !important;
        box-shadow: 0 10px 30px rgba(255, 78, 80, 0.55) !important;
    }

    /* Metric Glass Card */
    .metric-card {
        background: rgba(22, 27, 40, 0.65);
        border: 1px solid rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border-radius: 20px;
        padding: 22px 20px;
        position: relative;
        overflow: hidden;
        box-shadow: 0 10px 35px 0 rgba(0, 0, 0, 0.4);
        transition: transform 0.3s ease, border-color 0.3s ease, box-shadow 0.3s ease;
    }
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, #38EF7D 0%, #11998E 50%, #FF4E50 100%);
    }
    .metric-card:hover {
        transform: translateY(-5px);
        border-color: rgba(56, 239, 125, 0.4);
        box-shadow: 0 15px 40px 0 rgba(56, 239, 125, 0.15);
    }
    .metric-title {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        font-weight: 700;
        color: #8B949E;
        margin-bottom: 8px;
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 900;
        background: linear-gradient(90deg, #FFFFFF 0%, #38EF7D 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.1;
    }
    .metric-sub {
        font-size: 0.82rem;
        color: #A3B3C2;
        margin-top: 6px;
        font-weight: 500;
    }

    /* Pokémon Profile Card */
    .pkmn-card {
        background: rgba(24, 30, 44, 0.8);
        border-radius: 24px;
        padding: 26px;
        backdrop-filter: blur(16px);
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.6);
        text-align: center;
        position: relative;
        transition: all 0.4s ease;
    }
    .pkmn-card:hover {
        transform: translateY(-4px);
    }
    .pkmn-sprite-container {
        display: flex;
        justify-content: center;
        align-items: center;
        min-height: 140px;
        margin-bottom: 10px;
    }
    .pkmn-sprite {
        width: 145px;
        filter: drop-shadow(0 10px 20px rgba(0,0,0,0.6));
        animation: float 4s ease-in-out infinite;
    }
    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-8px); }
    }
    .pkmn-name {
        font-size: 1.9rem;
        font-weight: 900;
        color: #FFFFFF;
        text-transform: capitalize;
        margin-top: 6px;
        letter-spacing: 0.5px;
    }
    .pkmn-genus {
        font-size: 0.9rem;
        color: #8B949E;
        font-style: italic;
        margin-bottom: 14px;
        font-weight: 500;
    }

    /* Type Badges */
    .type-badge {
        display: inline-block;
        padding: 5px 16px;
        border-radius: 30px;
        font-size: 0.82rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        color: #FFFFFF;
        margin: 3px 5px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }

    /* Stat Bar visualizer */
    .stat-row {
        display: flex;
        align-items: center;
        margin: 6px 0;
        font-size: 0.82rem;
    }
    .stat-label {
        width: 75px;
        text-align: right;
        padding-right: 10px;
        font-weight: 700;
        color: #8B949E;
        text-transform: uppercase;
        font-size: 0.78rem;
    }
    .stat-num {
        width: 35px;
        font-weight: 800;
        color: #FFFFFF;
        text-align: right;
        padding-right: 8px;
    }
    .stat-track {
        flex: 1;
        background: rgba(255, 255, 255, 0.08);
        height: 8px;
        border-radius: 6px;
        overflow: hidden;
        position: relative;
    }
    .stat-fill {
        height: 100%;
        border-radius: 6px;
        transition: width 0.6s ease;
    }

    /* Custom Header Banner */
    .main-header {
        text-align: center;
        padding: 35px 20px 25px 20px;
        background: rgba(22, 27, 40, 0.5);
        border-radius: 24px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(16px);
        margin-bottom: 25px;
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.3);
    }
    .main-title {
        font-size: 3.2rem;
        font-weight: 900;
        background: linear-gradient(90deg, #FF4E50 0%, #F9D423 40%, #38EF7D 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 12px;
        letter-spacing: -0.5px;
    }
    .main-subtitle {
        font-size: 1.15rem;
        color: #A3B3C2;
        max-width: 800px;
        margin: 0 auto;
        line-height: 1.5;
        font-weight: 400;
    }

    /* VS Badge for Battle Arena */
    .vs-container {
        display: flex;
        justify-content: center;
        align-items: center;
        height: 100%;
        padding: 20px 0;
    }
    .vs-badge {
        font-size: 2rem;
        font-weight: 900;
        background: linear-gradient(135deg, #FF4E50, #F9D423);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 10px 24px;
        border-radius: 50px;
        border: 2px solid rgba(255, 78, 80, 0.5);
        box-shadow: 0 0 25px rgba(255, 78, 80, 0.4);
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def get_type_color(type_name: str) -> str:
    """
    Return hex color code for Pokémon type.
    """
    return TYPE_COLORS.get(str(type_name).lower(), '#68A090')


def render_type_badge(type_name: str) -> str:
    """
    Return HTML code for a styled pill badge.
    """
    if not type_name or type_name.lower() == 'none':
        return ""
    color = get_type_color(type_name)
    return f'<span class="type-badge" style="background-color: {color};">{type_name}</span>'


def render_metric_card(title: str, value: Any, subtext: str = "", icon: str = "⚡"):
    """
    Render a custom glassmorphic metric card.
    """
    html = f'<div class="metric-card"><div class="metric-title">{icon} {title}</div><div class="metric-value">{value}</div><div class="metric-sub">{subtext}</div></div>'
    st.markdown(html, unsafe_allow_html=True)


def render_pokemon_card(pkmn: pd.Series):
    """
    Render Pokémon header profile card with elemental glow, sprite, genus, type badges, description, and visual stat bars.
    """
    t1 = str(pkmn.get('type_1', '')).lower()
    type_color = get_type_color(t1)
    
    t1_badge = render_type_badge(pkmn.get('type_1', ''))
    t2_badge = render_type_badge(pkmn.get('type_2', ''))
    
    sprite = pkmn.get('sprite_url', '')
    if pd.notnull(sprite) and str(sprite).startswith('http'):
        img_html = f'<div class="pkmn-sprite-container"><img src="{sprite}" class="pkmn-sprite"></div>'
    else:
        img_html = '<div class="pkmn-sprite-container" style="font-size: 4rem;">🐉</div>'

    # Generate Stat Progress Bars without leading whitespace
    stats_config = [
        ('HP', pkmn.get('hp', 0), 255),
        ('Attack', pkmn.get('attack', 0), 190),
        ('Defense', pkmn.get('defense', 0), 230),
        ('Sp. Atk', pkmn.get('sp_attack', 0), 194),
        ('Sp. Def', pkmn.get('sp_defense', 0), 230),
        ('Speed', pkmn.get('speed', 0), 200),
    ]

    stat_rows = []
    for label, val, max_val in stats_config:
        try:
            val_num = float(val)
        except (ValueError, TypeError):
            val_num = 0.0
        pct = min(100.0, max(5.0, (val_num / max_val) * 100.0))
        
        if val_num >= 100:
            bar_color = "linear-gradient(90deg, #38EF7D, #11998E)"
        elif val_num >= 75:
            bar_color = "linear-gradient(90deg, #00F2FE, #4FACFE)"
        elif val_num >= 50:
            bar_color = "linear-gradient(90deg, #F7B731, #FA8231)"
        else:
            bar_color = "linear-gradient(90deg, #FF6B6B, #EE5253)"

        stat_rows.append(
            f'<div class="stat-row">'
            f'<div class="stat-label">{label}</div>'
            f'<div class="stat-num">{int(val_num)}</div>'
            f'<div class="stat-track"><div class="stat-fill" style="width: {pct:.1f}%; background: {bar_color};"></div></div>'
            f'</div>'
        )

    stat_bars_html = "".join(stat_rows)
    card_style = f"border: 1px solid {type_color}66; box-shadow: 0 12px 35px {type_color}25, inset 0 0 25px {type_color}10;"
    desc_str = str(pkmn.get('description', 'No entry available.'))

    html = (
        f'<div class="pkmn-card" style="{card_style}">'
        f'{img_html}'
        f'<div class="pkmn-name">#{pkmn.get("pokedex_id", "?")} {pkmn.get("name", "Unknown")}</div>'
        f'<div class="pkmn-genus">{pkmn.get("genus", "")} • Gen {pkmn.get("generation", "")}</div>'
        f'<div style="margin-bottom: 14px;">{t1_badge} {t2_badge}</div>'
        f'<p style="font-size: 0.88rem; color: #C9D1D9; line-height: 1.4; margin-top: 8px; margin-bottom: 16px;">"{desc_str}"</p>'
        f'<div style="text-align: left; background: rgba(0,0,0,0.25); padding: 12px 14px; border-radius: 16px; margin-bottom: 14px;">'
        f'<div style="font-size: 0.75rem; font-weight: 800; text-transform: uppercase; color: #8B949E; margin-bottom: 8px; letter-spacing: 0.8px;">Base Stat Profile</div>'
        f'{stat_bars_html}'
        f'</div>'
        f'<div style="display: flex; justify-content: space-around; border-top: 1px solid rgba(255,255,255,0.1); padding-top: 12px; font-size: 0.82rem; color: #A3B3C2;">'
        f'<div><strong>Height:</strong> {pkmn.get("height_m", 0)} m</div>'
        f'<div><strong>Weight:</strong> {pkmn.get("weight_kg", 0)} kg</div>'
        f'<div><strong>Stat Tier:</strong> <span style="color: #38EF7D; font-weight: 700;">{pkmn.get("stat_tier", "N/A")}</span></div>'
        f'</div></div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def calculate_type_multiplier(attacker_type: str, defender_type1: str, defender_type2: str = 'none') -> float:
    """
    Calculate elemental damage multiplier based on attacker move type vs defender types.
    """
    mult1 = TYPE_EFFECTIVENESS.get(attacker_type.lower(), {}).get(defender_type1.lower(), 1.0)
    mult2 = 1.0
    if defender_type2 and defender_type2.lower() != 'none':
        mult2 = TYPE_EFFECTIVENESS.get(attacker_type.lower(), {}).get(defender_type2.lower(), 1.0)
    return mult1 * mult2


def simulate_battle(pkmn1: pd.Series, pkmn2: pd.Series) -> Dict[str, Any]:
    """
    Simulate turn-based battle between two Pokémon with damage formulas, speed initiative, and log generation.
    """
    hp1 = float(pkmn1['hp']) * 3.5 + 50
    hp2 = float(pkmn2['hp']) * 3.5 + 50
    max_hp1, max_hp2 = hp1, hp2

    name1 = str(pkmn1['name']).capitalize()
    name2 = str(pkmn2['name']).capitalize()

    speed1 = float(pkmn1['speed'])
    speed2 = float(pkmn2['speed'])

    # Determine first turn based on speed
    p1_first = speed1 >= speed2

    battle_log = []
    battle_log.append(f"⚔️ **BATTLE START**: {name1} (HP: {int(max_hp1)}) vs {name2} (HP: {int(max_hp2)})")
    battle_log.append(f"⚡ Speed Check: {name1} ({int(speed1)}) vs {name2} ({int(speed2)}). **{name1 if p1_first else name2}** takes the initiative!")

    turn = 1
    while hp1 > 0 and hp2 > 0 and turn <= 25:
        battle_log.append(f"\n--- **ROUND {turn}** ---")
        
        # Turn order logic
        attackers = [(pkmn1, pkmn2, hp1, hp2)] if p1_first else [(pkmn2, pkmn1, hp2, hp1)]
        
        for atk, dfd, cur_atk_hp, cur_dfd_hp in attackers:
            if cur_atk_hp <= 0:
                continue
            
            atk_name = str(atk['name']).capitalize()
            dfd_name = str(dfd['name']).capitalize()
            
            # Physical vs Special choice
            use_special = float(atk['sp_attack']) > float(atk['attack'])
            atk_stat = float(atk['sp_attack']) if use_special else float(atk['attack'])
            dfd_stat = float(dfd['sp_defense']) if use_special else float(dfd['defense'])
            attack_type = str(atk['type_1'])

            mult = calculate_type_multiplier(attack_type, str(dfd['type_1']), str(dfd['type_2']))
            
            # Damage formula (Base Power 70)
            raw_damage = (((2 * 50 / 5 + 2) * 70 * (atk_stat / max(1, dfd_stat))) / 50 + 2)
            random_factor = random.uniform(0.85, 1.0)
            damage = int(raw_damage * mult * random_factor)
            
            # Critical hit check (10% chance)
            is_crit = random.random() < 0.10
            if is_crit:
                damage = int(damage * 1.5)

            if atk_name == name1:
                hp2 = max(0, hp2 - damage)
            else:
                hp1 = max(0, hp1 - damage)

            eff_msg = ""
            if mult >= 2.0:
                eff_msg = "🔥 **It's super effective!**"
            elif mult == 0.0:
                eff_msg = "🛡️ **It had no effect...**"
            elif mult <= 0.5:
                eff_msg = "💧 **It's not very effective...**"
            
            crit_msg = " 💥 **CRITICAL HIT!**" if is_crit else ""
            
            move_cat = "Special" if use_special else "Physical"
            battle_log.append(
                f"• **{atk_name}** used {attack_type.capitalize()} {move_cat} Attack! Deals **{damage}** damage.{crit_msg} {eff_msg}"
            )

            if hp1 <= 0 or hp2 <= 0:
                break

        # Swap initiative slightly with random chance for dynamic battle
        turn += 1

    winner = name1 if hp1 > 0 else (name2 if hp2 > 0 else "Draw")
    battle_log.append(f"\n🏆 **BATTLE END**: **{winner}** wins the battle!")

    return {
        'winner': winner,
        'final_hp1': max(0, int(hp1)),
        'final_hp2': max(0, int(hp2)),
        'max_hp1': int(max_hp1),
        'max_hp2': int(max_hp2),
        'turns': turn - 1,
        'battle_log': battle_log
    }
