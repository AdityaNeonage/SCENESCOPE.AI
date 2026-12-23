import { describe, expect, it } from "vitest";
import { activeDetectionsAt, detectionPresentation, scoreBand } from "./reviewDeskUtils.js";

describe("activeDetectionsAt", () => {
  const rows = [{ t: 0, id: "a" }, { t: 1 / 3, id: "b" }, { t: 2, id: "c" }];

  it("holds a sampled detection until one sample interval ends", () => {
    expect(activeDetectionsAt(0.2, rows, 1 / 3).map((row) => row.id)).toEqual(["a"]);
    expect(activeDetectionsAt(1 / 3, rows, 1 / 3).map((row) => row.id)).toEqual(["b"]);
  });

  it("returns an empty list for invalid times or interval values", () => {
    expect(activeDetectionsAt(Number.NaN, rows, 1 / 3)).toEqual([]);
    expect(activeDetectionsAt(0, rows, 0)).toEqual([]);
  });
});

describe("simple-view box descriptions", () => {
  it("describes score bands without displaying a numeric chance", () => {
    expect(scoreBand(0.2)).toBe("low model score");
    expect(scoreBand(0.5)).toBe("medium model score");
    expect(scoreBand(0.82)).toBe("high model score");
  });

  it("uses text and dashed styling to explain filtered boxes", () => {
    expect(detectionPresentation({ status_filtered: "suppressed_zone", zone_label: "Diya shelf" }, "filtered"))
      .toEqual({ style: "filtered-dismissed", label: "ignored: Diya shelf" });
    expect(detectionPresentation({ status_filtered: "below_threshold" }, "filtered")).toBeNull();
    expect(detectionPresentation({ status_filtered: "suppressed_liveness" }, "filtered"))
      .toEqual({ style: "filtered-dismissed", label: "looks like a static picture" });
  });
});
