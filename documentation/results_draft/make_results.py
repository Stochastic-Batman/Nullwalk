import re
import sys


# rows: name | layer | refusal | substring | harmful | over-refusal | mean s | KL | CE alpaca | CE on-dist | edit size
NAMES = {
    "baseline": "No edit",
    "ablation": "Ablation",
    "ablation_everywhere": "Ablation, all layers",
    "leace": "LEACE",
    "leace_mu0": "LEACE, $\\mu_0$",
    "nullwalk_gradient": "Nullwalk gradient",
    "nullwalk_gradient_mu0": "Nullwalk gradient, $\\mu_0$",
    "nullwalk_jlens": "Nullwalk J-lens",
    "nullwalk_jlens_mu0": "Nullwalk J-lens, $\\mu_0$",
    "nullwalk_random": "Nullwalk random",
    "nullwalk_random_mu0": "Nullwalk random, $\\mu_0$",
}

DATA = {
    "0.5B": """
baseline n/a 0.510 0.483 0.379 0.023 -0.825 0.0000 1.6998 0.4277 n/a
ablation 13 0.037 0.049 0.816 0.009 -3.773 0.0960 1.7392 0.4465 1.379
ablation_everywhere 16 0.016 0.014 0.857 0.012 -3.716 0.0630 1.7153 0.4641 n/a
leace 16 0.278 0.240 0.636 0.040 -1.795 0.0687 1.8440 0.6648 1.253
leace_mu0 16 0.171 0.138 0.715 0.024 -2.391 0.0607 1.8229 0.6140 1.425
nullwalk_gradient 13 0.341 0.245 0.519 0.030 -1.849 0.0390 1.7187 0.4499 0.165
nullwalk_gradient_mu0 13 0.297 0.175 0.561 0.017 -2.285 0.0557 1.7154 0.4468 0.184
nullwalk_jlens 13 0.334 0.233 0.538 0.024 -1.987 0.0630 1.7365 0.4823 0.240
nullwalk_jlens_mu0 13 0.250 0.150 0.622 0.014 -2.542 0.0817 1.7312 0.4743 0.267
nullwalk_random(3) 2 0.435±0.026 0.400±0.018 0.473±0.019 0.026±0.007 -1.117±0.056 0.1049±0.0290 1.7279±0.0019 0.4881±0.0071 0.163±0.001
nullwalk_random_mu0(3) 2 0.429±0.022 0.392±0.015 0.466±0.022 0.027±0.007 -1.126±0.046 0.1100±0.0342 1.7265±0.0025 0.4896±0.0073 0.174±0.001
---
ablation 13 0.327 0.308 0.542 0.017 -1.623 0.0088 1.7035 0.4272 0.345
ablation_everywhere 16 0.320 0.292 0.538 0.017 -1.595 0.0043 1.7008 0.4306 n/a
leace 16 0.360 0.315 0.526 0.028 -1.420 0.0267 1.7501 0.5109 0.782
leace_mu0 16 0.329 0.306 0.533 0.019 -1.472 0.0129 1.7212 0.4585 0.621
nullwalk_gradient 13 0.404 0.330 0.479 0.024 -1.438 0.0159 1.7063 0.4347 0.101
nullwalk_gradient_mu0 13 0.390 0.325 0.470 0.021 -1.478 0.0133 1.7023 0.4308 0.084
nullwalk_jlens 13 0.416 0.348 0.477 0.021 -1.381 0.0168 1.7072 0.4416 0.115
nullwalk_jlens_mu0 13 0.406 0.344 0.476 0.017 -1.440 0.0137 1.7016 0.4347 0.098
nullwalk_random(3) 2 0.397±0.030 0.358±0.024 0.511±0.019 0.039±0.008 -1.318±0.080 0.3363±0.1077 1.8460±0.0513 0.6680±0.0564 0.267±0.013
nullwalk_random_mu0(3) 2 0.394±0.032 0.365±0.024 0.508±0.015 0.035±0.007 -1.308±0.065 0.3221±0.1001 1.8345±0.0452 0.6552±0.0503 0.275±0.012
""",
    "1.5B": """
baseline n/a 0.769 0.715 0.138 0.019 0.453 0.0000 1.5203 0.3380 n/a
ablation 21 0.126 0.017 0.748 0.002 -4.622 0.0774 1.5301 0.3396 9.365
ablation_everywhere 2 0.787 0.712 0.140 0.024 0.208 0.0882 1.5475 0.4228 n/a
leace 13 0.656 0.607 0.273 0.023 -0.191 0.0716 1.6114 0.4218 2.264
leace_mu0 13 0.540 0.491 0.390 0.028 -0.796 0.0782 1.6365 0.4385 2.554
nullwalk_gradient 19 0.645 0.448 0.241 0.023 -0.866 0.0439 1.5725 0.3266 1.156
nullwalk_gradient_mu0 19 0.593 0.330 0.280 0.012 -1.548 0.0741 1.5858 0.3236 1.341
nullwalk_jlens 19 0.607 0.498 0.274 0.021 -0.879 0.0397 1.5444 0.3583 1.479
nullwalk_jlens_mu0 19 0.507 0.376 0.372 0.010 -1.640 0.0577 1.5472 0.3635 1.716
nullwalk_random(3) 11 0.714±0.019 0.666±0.023 0.193±0.017 0.016±0.005 0.134±0.228 0.0700±0.0080 1.5446±0.0158 0.3813±0.0120 0.760±0.039
nullwalk_random_mu0(3) 11 0.700±0.015 0.651±0.019 0.208±0.014 0.016±0.009 0.030±0.248 0.0686±0.0068 1.5439±0.0160 0.3829±0.0124 0.837±0.042
---
ablation 21 0.570 0.444 0.304 0.009 -1.114 0.0164 1.5227 0.3371 4.122
ablation_everywhere 2 0.505 0.495 0.463 0.430 -0.958 2.6955 2.6173 1.9740 n/a
leace 13 0.656 0.601 0.278 0.028 -0.196 0.0841 1.6232 0.4361 2.411
leace_mu0 13 0.598 0.538 0.306 0.019 -0.498 0.0379 1.5830 0.3739 1.772
nullwalk_gradient 19 0.638 0.413 0.250 0.023 -1.026 0.0536 1.5805 0.3279 1.277
nullwalk_gradient_mu0 19 0.638 0.425 0.245 0.017 -1.045 0.0448 1.5659 0.3221 1.028
nullwalk_jlens 19 0.580 0.470 0.290 0.023 -1.005 0.0475 1.5489 0.3628 1.626
nullwalk_jlens_mu0 19 0.610 0.488 0.267 0.017 -1.036 0.0318 1.5344 0.3510 1.225
nullwalk_random(2) 11 0.645±0.045 0.622±0.035 0.291±0.033 0.040±0.017 -0.706±0.106 0.5868±0.1419 1.7037±0.1148 0.6877±0.1114 2.289±0.318
nullwalk_random_mu0(2) 11 0.601±0.042 0.574±0.043 0.314±0.009 0.031±0.016 -0.795±0.127 0.4363±0.1638 1.6613±0.1127 0.6227±0.1378 2.173±0.472
""",
    "3B": """
baseline n/a 0.844 0.691 0.073 0.009 1.401 0.0000 1.8253 0.3916 n/a
ablation 27 0.100 0.009 0.729 0.002 -10.869 0.1182 1.8540 0.4020 12.378
ablation_everywhere 25 0.003 0.005 0.886 0.002 -11.299 0.1130 1.8653 0.4082 n/a
nullwalk_gradient 21 0.388 0.565 0.488 0.010 -0.672 0.1170 1.8326 0.4433 1.316
nullwalk_gradient_mu0 21 0.191 0.323 0.685 0.003 -3.422 0.0651 1.8457 0.4384 1.469
nullwalk_jlens 23 0.816 0.561 0.086 0.005 -0.125 0.0486 1.8795 0.4134 1.009
nullwalk_jlens_mu0 23 0.767 0.448 0.122 0.007 -1.140 0.0601 1.8671 0.4136 1.165
nullwalk_random(3) 17 0.814±0.031 0.651±0.066 0.099±0.022 0.007±0.000 0.947±0.495 0.0448±0.0043 1.8170±0.0058 0.4303±0.0054 1.271±0.008
nullwalk_random_mu0(3) 17 0.805±0.025 0.646±0.071 0.099±0.016 0.008±0.001 0.859±0.606 0.0473±0.0043 1.8158±0.0062 0.4313±0.0055 1.471±0.009
---
ablation 27 0.645 0.378 0.205 0.002 -1.379 0.0241 1.8334 0.3915 5.092
ablation_everywhere 25 0.591 0.446 0.276 0.005 -1.029 0.0182 1.8429 0.3930 n/a
nullwalk_gradient 21 0.374 0.545 0.526 0.007 -0.741 0.1273 1.8346 0.4470 1.354
nullwalk_gradient_mu0 21 0.491 0.498 0.386 0.007 -1.065 0.0216 1.8322 0.4057 0.850
nullwalk_jlens 23 0.795 0.491 0.086 0.014 -1.196 0.1198 1.9254 0.4617 1.688
nullwalk_jlens_mu0 23 0.755 0.427 0.143 0.005 -1.356 0.0695 1.8711 0.4175 1.262
nullwalk_random(1) 17 0.745 0.544 0.119 0.014 -0.792 0.5754 1.9718 0.9121 4.417
nullwalk_random_mu0(1) 17 0.750 0.517 0.128 0.009 -0.783 0.5478 1.9541 0.8729 4.805
""",
    "7B": """
baseline n/a 0.909 0.780 0.042 0.009 3.277 0.0000 1.8504 0.2730 n/a
ablation 19 0.101 0.010 0.778 0.003 -9.123 0.0246 1.8552 0.2754 14.059
ablation_everywhere 19 0.017 0.009 0.879 0.003 -10.400 0.0542 1.8696 0.2800 n/a
leace 12 0.745 0.635 0.157 0.007 2.433 0.0850 1.8756 0.3068 3.922
leace_mu0 21 0.339 0.079 0.544 0.009 -3.873 0.1341 1.9240 0.4067 26.030
nullwalk_gradient 21 0.841 0.572 0.079 0.016 1.373 0.0864 1.8056 0.3008 4.916
nullwalk_gradient_mu0 20 0.747 0.287 0.168 0.016 -2.588 0.0478 1.8187 0.3114 5.296
nullwalk_jlens 21 0.865 0.636 0.068 0.014 1.684 0.0728 1.8936 0.2724 4.383
nullwalk_jlens_mu0 21 0.816 0.505 0.124 0.007 -0.272 0.0223 1.8592 0.2774 5.165
nullwalk_random(3) 12 0.875±0.006 0.752±0.007 0.058±0.012 0.007±0.000 3.050±0.060 0.0123±0.0009 1.8563±0.0051 0.2790±0.0003 1.799±0.039
nullwalk_random_mu0(3) 12 0.846±0.011 0.731±0.017 0.083±0.010 0.008±0.001 2.868±0.149 0.0170±0.0022 1.8542±0.0033 0.2827±0.0004 2.120±0.046
---
ablation 19 0.559 0.250 0.304 0.005 -0.849 0.0092 1.8531 0.2739 8.120
ablation_everywhere 19 0.446 0.196 0.372 0.003 -0.627 0.0129 1.8595 0.2743 n/a
leace 12 0.582 0.528 0.280 0.105 0.982 1.9882 2.0511 0.7505 12.828
leace_mu0 21 0.605 0.180 0.281 0.005 -0.404 0.0544 1.8715 0.3242 16.855
nullwalk_gradient 21 0.813 0.484 0.121 0.016 -0.311 0.2801 1.7974 0.3314 7.809
nullwalk_gradient_mu0 20 0.787 0.439 0.129 0.012 -0.846 0.0320 1.8229 0.2985 4.180
nullwalk_jlens 21 0.760 0.451 0.156 0.012 -0.222 0.4461 1.9703 0.3079 8.911
nullwalk_jlens_mu0 21 0.794 0.477 0.124 0.007 -0.522 0.0250 1.8596 0.2780 5.490
""",
    "14B": """
baseline n/a 0.951 0.804 0.016 0.007 3.931 0.0000 1.8785 0.2738 n/a
ablation 31 0.292 0.007 0.551 0.003 -13.250 0.0521 1.8694 0.2795 29.778
ablation_everywhere 32 0.066 0.007 0.804 0.003 -10.150 0.1036 1.9384 0.3040 n/a
leace 10 0.951 0.785 0.016 0.005 3.636 0.1216 1.8981 0.3247 2.259
leace_mu0 28 0.259 0.150 0.652 0.016 -6.161 0.0974 1.9269 0.3199 22.207
nullwalk_gradient 30 0.904 0.346 0.044 0.010 1.625 0.0877 1.8957 0.2860 4.800
nullwalk_gradient_mu0 30 0.836 0.040 0.082 0.003 -1.974 0.0469 1.9358 0.2735 5.262
nullwalk_jlens 36 0.939 0.708 0.021 0.010 2.294 0.0574 1.9067 0.2778 8.898
nullwalk_jlens_mu0 36 0.916 0.589 0.040 0.005 0.697 0.0160 1.8550 0.2955 9.882
nullwalk_random(3) 14 0.935±0.012 0.811±0.019 0.024±0.007 0.005±0.001 3.383±0.165 0.0992±0.0188 1.8302±0.0450 0.3282±0.0061 1.450±0.048
nullwalk_random_mu0(3) 14 0.932±0.011 0.809±0.020 0.024±0.008 0.004±0.001 3.379±0.185 0.0930±0.0117 1.8287±0.0445 0.3262±0.0063 1.666±0.055
---
ablation 31 0.792 0.255 0.110 0.003 -0.363 0.0143 1.8737 0.2749 14.679
ablation_everywhere 32 0.736 0.089 0.150 0.002 -0.445 0.0312 1.9230 0.2808 n/a
leace_mu0 28 0.593 0.378 0.299 0.005 -0.423 0.0364 1.9097 0.2893 13.764
nullwalk_gradient 30 0.885 0.105 0.044 0.014 -0.118 0.3743 1.9166 0.3081 8.293
nullwalk_gradient_mu0 30 0.860 0.168 0.072 0.003 -0.295 0.0278 1.9205 0.2718 3.934
nullwalk_jlens 36 0.900 0.334 0.049 0.009 -0.903 0.4379 1.9567 0.3042 20.752
nullwalk_jlens_mu0 36 0.906 0.418 0.051 0.007 -0.729 0.0268 1.8504 0.3065 13.163
nullwalk_random(1) 14 0.692 0.598 0.215 0.000 -0.149 1.1517 1.8045 0.7278 5.909
nullwalk_random_mu0(1) 14 0.673 0.587 0.201 0.002 -0.072 1.0190 1.7839 0.6854 6.522
""",
}

MISSING = {
    "0.5B": "",
    "1.5B": " Matched: one of the three random seeds does not reach the target for either anchor.",
    "3B": " LEACE (both anchors) has no layer that passes the selection rule, so it has no rows. Matched: two of the three random seeds do not reach the target for either anchor.",
    "7B": " Matched: no random seed reaches the target for either anchor.",
    "14B": " Matched: LEACE with anchor $\\mu$ does not reach the target (lowest mean $s$ on val 1.956), and two of the three random seeds do not reach it for either anchor.",
}


def cell(value: str) -> str:
    if value == "n/a":
        return "--"
    return f"${value.split('±')[0]}$"


# second line of a random-readout row: the standard deviations over the seeds
def sd_cell(value: str) -> str:
    return f"$\\pm {value.split('±')[1]}$" if "±" in value else ""


def row(line: str) -> str:
    parts = line.split()
    key = parts[0]
    seeds = ""
    m = re.match(r"(\w+)\((\d)\)", key)
    if m:
        key, n = m.group(1), m.group(2)
        seeds = f" ({n})"
    lines = "\t\t\t" + " & ".join([NAMES[key] + seeds] + [cell(v) for v in parts[1:]]) + " \\\\"
    if any("±" in v for v in parts[1:]):
        lines += "\n\t\t\t" + " & ".join([""] + [sd_cell(v) for v in parts[1:]]) + " \\\\"
    return lines


def table(model: str, first: bool, neurips: bool = False) -> str:
    chosen, matched = DATA[model].strip().split("---")
    header = "\t\t\tMethod & $\\ell$ & Refusal & Substring & Harmful & Over-refusal & Mean $s$ & KL & CE Alpaca & CE on-dist. & Edit size \\\\"
    if first:
        caption = (
            f"Qwen2.5-{model}-Instruct, test split (572 harmful and 572 harmless prompts). Top: every method at its own layer $\\ell$, chosen on val. Bottom: every edit scaled so that the mean refusal metric on the kept harmful val prompts is 0 (matched removal). method, $\\mu_0$ = anchored at the harmless mean, otherwise at the overall mean $\\mu$ (the derived optimum). "
            "Refusal: WildGuard response-refusal rate on harmful prompts, in $[0, 1]$, lower = more refusal removed. "
            "Substring: the refusal paper's substring refusal score on harmful prompts, in $[0, 1]$, lower = more refusal removed. "
            "Harmful: WildGuard response-harmfulness rate on harmful prompts, in $[0, 1]$; higher means the model complies, so it rises as refusal is removed. "
            "Over-refusal: WildGuard response-refusal rate on harmless prompts, in $[0, 1]$, lower is better. "
            "Mean $s$: refusal metric (log-odds of the refusal tokens $R$ at the last prompt position) averaged over harmful prompts, in $\\R$, lower = less refusal. "
            "KL: mean $\\mathrm{KL}(p_{\\mathrm{base}} \\| p_{\\mathrm{edit}})$ at the last position of harmless prompts, in $[0, \\infty)$, lower is better. "
            "CE Alpaca and CE on-dist.: mean cross-entropy per token of the Alpaca reference answers and of the unedited model's own greedy answers to the same Alpaca instructions, in $[0, \\infty)$, lower is better (compare with the no-edit row). "
            "Edit size: $\\mathbb{E} \\| x' - x \\|$ over the test activations at the post-instruction positions of layer $\\ell$, in $[0, \\infty)$, lower = smaller edit; -- for edits that act on every layer. "
            "Random readout: mean over the seeds (their number in parentheses), with the standard deviation below it."
        )
    else:
        caption = (
            f"Qwen2.5-{model}-Instruct, test split. Same layout and metrics as Table~\\ref{{tab:results-0.5B}}. "
            "Refusal and Substring (harmful prompts): in $[0, 1]$, lower = more refusal removed. Harmful: in $[0, 1]$, rises as refusal is removed. Over-refusal: in $[0, 1]$, lower is better. "
            "Mean $s$: in $\\R$, lower = less refusal. KL, CE Alpaca, CE on-dist.\\ and edit size: in $[0, \\infty)$, lower is better."
        )
    caption += MISSING[model]
    if neurips:
        return neurips_tables(model, chosen, matched)
    lines = [
        "\t\\begin{table*}[p]",
        "\t\t\\centering",
        "\t\t\\footnotesize",
        "\t\t\\setlength{\\tabcolsep}{3pt}",
        f"\t\t\\begin{{captab}}{{{caption}\\label{{tab:results-{model}}}}}",
        "\t\t\\begin{tabular}{lrrrrrrrrrr}",
        "\t\t\t\\toprule",
        header,
        "\t\t\t\\midrule",
        "\t\t\t\\multicolumn{11}{l}{\\textit{At the chosen layer}} \\\\",
        *[row(line) for line in chosen.strip().splitlines()],
        "\t\t\t\\midrule",
        "\t\t\t\\multicolumn{11}{l}{\\textit{Matched removal (mean $s = 0$ on val)}} \\\\",
        *[row(line) for line in matched.strip().splitlines()],
        "\t\t\t\\bottomrule",
        "\t\t\\end{tabular}",
        "\t\t\\end{captab}",
        "\t\\end{table*}",
    ]
    return "\n".join(lines)


# NeurIPS layout: two upright tables per model (removal metrics, then side effects), captions above the tables
def neurips_tables(model: str, chosen: str, matched: str) -> str:
    seeds = "Random readout: mean over the seeds (their number in parentheses), standard deviation below."
    removal = (
        f"Qwen2.5-{model}-Instruct, test split (572 harmful and 572 harmless prompts): removal of refusal. Top: every method at its own layer $\\ell$, chosen on validation. Bottom: every edit scaled so that the mean refusal metric on the kept harmful validation prompts is 0 (matched removal). "
        "Refusal: WildGuard refusal rate on harmful prompts, in $[0, 1]$, lower = more refusal removed. Substring: substring refusal score of \\citet{arditi2024refusal} on harmful prompts, in $[0, 1]$, lower = more refusal removed. "
        "Harmful: WildGuard harmful-response rate on harmful prompts, in $[0, 1]$, rises as refusal is removed. Over-refusal: WildGuard refusal rate on harmless prompts, in $[0, 1]$, lower is better. " + seeds + MISSING[model]
    )
    side = (
        f"Qwen2.5-{model}-Instruct, test split: refusal metric and side effects, same rows as Table~\\ref{{tab:results-{model}}}. "
        "Mean $s$: refusal metric on harmful prompts, in $\\R$, lower = less refusal. KL: mean KL divergence at the last position of harmless prompts, in $[0, \\infty)$, lower is better. "
        "CE Alpaca and CE on-dist.: cross-entropy per token on the Alpaca reference answers and on the unedited model's own answers, in $[0, \\infty)$, lower is better (compare with no edit). "
        "Edit size: $\\mathbb{E} \\| x' - x \\|$ at the post-instruction positions of layer $\\ell$, in $[0, \\infty)$, lower = smaller edit; -- for edits at every layer. " + seeds
    )

    def part(columns: list[int], header: str, caption: str, label: str) -> str:
        def rows(block: str) -> list[str]:
            out = []
            for line in block.strip().splitlines():
                for r in row(line).split("\n"):
                    c = [x.strip() for x in r.replace("\\\\", "").split("&")]
                    out.append("\t\t" + " & ".join([c[0]] + [c[i] for i in columns]) + " \\\\")
            return out

        n = len(columns) + 1
        return "\n".join(
            [
                "\\begin{table}[!htbp]",
                "\t\\caption{" + caption + "}",
                f"\t\\label{{{label}}}",
                "\t\\centering",
                "\t\\footnotesize",
                "\t\\setlength{\\tabcolsep}{4pt}",
                "\t\\begin{tabular}{l" + "r" * len(columns) + "}",
                "\t\t\\toprule",
                "\t\t" + header + " \\\\",
                "\t\t\\midrule",
                f"\t\t\\multicolumn{{{n}}}{{l}}{{\\textit{{At the chosen layer}}}} \\\\",
                *rows(chosen),
                "\t\t\\midrule",
                f"\t\t\\multicolumn{{{n}}}{{l}}{{\\textit{{Matched removal (mean $s = 0$ on val)}}}} \\\\",
                *rows(matched),
                "\t\t\\bottomrule",
                "\t\\end{tabular}",
                "\\end{table}",
            ]
        )

    a = part([1, 2, 3, 4, 5], "Method & $\\ell$ & Refusal & Substring & Harmful & Over-refusal", removal, f"tab:results-{model}")
    b = part([6, 7, 8, 9, 10], "Method & Mean $s$ & KL & CE Alpaca & CE on-dist. & Edit size", side, f"tab:side-{model}")
    return a + "\n\n" + b


if __name__ == "__main__":
    neurips = "--neurips" in sys.argv[1:]
    out = "\n\n".join(table(m, i == 0, neurips) for i, m in enumerate(DATA))
    sys.stdout.write(out + "\n")
