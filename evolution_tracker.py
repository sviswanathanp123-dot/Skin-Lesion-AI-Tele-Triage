from preprocessing import remove_hair, segment_and_abcde

def compare_lesion_evolution(day1_np, day30_np):
    clean1 = remove_hair(day1_np)
    clean30 = remove_hair(day30_np)

    seg1, area1, _ = segment_and_abcde(clean1)
    seg30, area30, _ = segment_and_abcde(clean30)

    if area1 == 0:
        return seg1, seg30, 0.0, "Unable to detect baseline lesion boundary clearly."

    growth_pct = round(((area30 - area1) / area1) * 100, 2)

    if growth_pct > 10.0:
        alert = f"RAPID EVOLUTION ALERT: Lesion expanded by +{growth_pct}% in 30 days!"
    elif growth_pct > 0:
        alert = f"MILD PROGRESSION: +{growth_pct}% size change detected. Continue monitoring."
    else:
        alert = f"STABLE LESION: No size expansion detected ({growth_pct}%)."

    return seg1, seg30, growth_pct, alert
