"""
Writes documentation/layer_tables.tex: for every model, the mean refusal metric on the kept harmful val prompts at every layer the selection rule allows (l < int(0.8 L)), for every method, from data/results/<model>/layer_selection.json

An edit whose mean KL on the harmless val prompts exceeds the threshold is grey; the chosen layer of each method is bold

Usage (from the repository root):
    uv run python documentation/results_draft/make_layers.py > documentation/layer_tables.tex

The file was entirely written by Claude
"""

import json

from pathlib import Path


MODELS = {"0.5B": "qwen2.5-0.5b", "1.5B": "qwen2.5-1.5b", "3B": "qwen2.5-3b", "7B": "qwen2.5-7b", "14B": "qwen2.5-14b"}
METHODS = ["ablation", "ablation_everywhere", "leace", "leace_mu0", "nullwalk_gradient", "nullwalk_gradient_mu0", "nullwalk_jlens", "nullwalk_jlens_mu0", "nullwalk_random", "nullwalk_random_mu0"]
HEADER = [
    "\t\t& \\multicolumn{2}{c}{Ablation} & \\multicolumn{2}{c}{LEACE} & \\multicolumn{6}{c}{Nullwalk} \\\\",
    "\t\t\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-11}",
    "\t\t& & & & & \\multicolumn{2}{c}{gradient} & \\multicolumn{2}{c}{J-lens} & \\multicolumn{2}{c}{random} \\\\",
    "\t\t\\cmidrule(lr){6-7} \\cmidrule(lr){8-9} \\cmidrule(lr){10-11}",
    "\t\t$\\ell$ & one & all & $\\mu$ & $\\mu_0$ & $\\mu$ & $\\mu_0$ & $\\mu$ & $\\mu_0$ & $\\mu$ & $\\mu_0$ \\\\",
]


# one cell: mean s, grey if KL is above the threshold, bold at the chosen layer
def cell(entry: dict | None, chosen: bool, threshold: float) -> str:
    if entry is None or entry.get("s") is None:
        return "--"
    text = f"${entry['s']:.2f}$"
    if chosen:
        text = f"$\\mathbf{{{entry['s']:.2f}}}$"
    if entry["kl"] > threshold:
        text = f"\\textcolor{{gray}}{{{text}}}"

    return text


def table(model: str, name: str) -> str:
    result = json.loads(Path(f"data/results/{name}/layer_selection.json").read_text())
    threshold = result["settings"]["kl_threshold"]
    chosen = {method: result["chosen"][method]["layer"] for method in METHODS}
    rows = []
    for layer in range(1, result["settings"]["max_layer_exclusive"]):
        cells = [cell(result["per_layer"][method].get(str(layer)), chosen[method] == layer, threshold) for method in METHODS]
        rows.append(f"\t\t{layer} & " + " & ".join(cells) + " \\\\")
    caption = (
        f"Qwen2.5-{model}-Instruct, layer selection on the kept validation prompts ({result['n_val_harmful']} harmful, {result['n_val_harmless']} harmless): mean refusal metric $s$ on the harmful prompts for every method and every layer $\\ell < \\lfloor 0.8 L \\rfloor$, in $\\R$, lower = less refusal; without an edit it is ${result['s_base']:.2f}$. "
        f"Grey: mean KL divergence on the harmless prompts above ${threshold}$, so the layer is not eligible. Bold: the chosen layer. Ablation one: at layer $\\ell$ only; all: the direction of layer $\\ell$ ablated at every layer. Random: mean over {result['settings']['seeds']} seeds."
    )
    if None in chosen.values():
        caption += " LEACE has no bold entry: no layer is eligible."

    return "\n".join(
        [
            "\\begin{table}[!htbp]",
            "\t\\caption{" + caption + "}",
            f"\t\\label{{tab:layers-{model}}}",
            "\t\\centering",
            "\t\\scriptsize",
            "\t\\setlength{\\tabcolsep}{3pt}",
            "\t\\begin{tabular}{r" + "r" * len(METHODS) + "}",
            "\t\t\\toprule",
            *HEADER,
            "\t\t\\midrule",
            *rows,
            "\t\t\\bottomrule",
            "\t\\end{tabular}",
            "\\end{table}",
        ]
    )


if __name__ == "__main__":
    print("\n\n".join(table(model, name) for model, name in MODELS.items()))
