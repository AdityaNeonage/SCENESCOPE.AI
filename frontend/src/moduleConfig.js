export const MODULE_CONFIG = {
  fire: {
    label: "Fire review",
    primary: true,
    description: "Review possible fire-like activity in sampled image or video frames.",
    caveat: "Flags visible flame-like patterns in the selected media.",
  },
  objects: {
    label: "Common objects",
    primary: false,
    description: "Review common object labels from the general-purpose detector.",
    caveat: "General-purpose object detector; results depend on image conditions and framing.",
  },
  weapon: {
    label: "Possible firearm-like object",
    primary: false,
    description: "Experimental visual matches that require careful human review.",
    caveat: "Experimental: high false-positive risk; treat any result as a prompt for human review only.",
  },
  injury: {
    label: "Injury appearance",
    primary: false,
    description: "Appearance labels from the trained detector.",
    caveat: "Appearance-based labels only; seek qualified clinical advice for health concerns.",
  },
  number_plate: {
    label: "Number plate",
    primary: false,
    description: "Locate plate-shaped regions in the image or video.",
    caveat: "Locates plates; does not read the number.",
  },
  currency: {
    label: "Currency-like object",
    primary: false,
    description: "Locate currency-like regions in the image or video.",
    caveat: "Locates currency-like objects; does not identify denomination or authenticity.",
  },
};

export function moduleEvaluationLabel(moduleKey, evaluation) {
  if (moduleKey !== "fire") return "Experimental, not independently evaluated";
  const hasIndependenceWarning = evaluation?.warnings?.some((warning) => /NOT independent test results/i.test(warning));
  if (evaluation?.has_data && !hasIndependenceWarning) {
    return `Evaluated on ${evaluation.clip_counts?.total ?? 0} clips`;
  }
  return "Evaluation in progress";
}
