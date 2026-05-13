import SoftmaxRegression from "./SoftmaxRegression.js";

const data = [
  // Class A (roughly bottom-left cluster)
  [1, 1, 2, "A"],
  [1, 1.5, 1.8, "A"],
  [1, 2, 1, "A"],
  [1, 2.2, 2.5, "A"],
  [1, 1.2, 2.8, "A"],
  [1, 2.5, 1.5, "A"],

  // Class B (middle diagonal cluster)
  [1, 3, 3, "B"],
  [1, 3.5, 2.5, "B"],
  [1, 4, 3.5, "B"],
  [1, 4.5, 4, "B"],
  [1, 3.2, 3.8, "B"],
  [1, 4.2, 2.8, "B"],

  // Class C (upper-right cluster)
  [1, 6, 6, "C"],
  [1, 6.5, 5.5, "C"],
  [1, 7, 6.8, "C"],
  [1, 7.5, 7.2, "C"],
  [1, 6.8, 7.5, "C"],
  [1, 7.2, 6.3, "C"],

  // Overlap / edge cases (intentionally tricky)
  [1, 2.8, 2.7, "A"], // near B
  [1, 3.1, 3.2, "A"], // mislabeled-ish
  [1, 5.5, 5.2, "B"], // near C
  [1, 5.8, 5.8, "B"], // boundary
  [1, 4.8, 4.5, "C"], // confusing point
];

try {
  const model = new SoftmaxRegression(data, 0.01, 10000);
  model.train();

  console.log("\n=== TRAINING SUMMARY (SOFTMAX REGRESSION) ===");
  console.log(`Epochs: ${model.getEpochCount}`);

  console.log("\n=== CLASSES ===");
  console.table(model.classes.map((c, i) => ({
    index: i,
    class: c
  })));

  console.log("\n=== FINAL WEIGHTS ===");
  console.table(model.getWeights.map((weights, classIndex) => ({
    class: model.classes[classIndex],
    weights: weights.map(w => w.toFixed(4)).join(", ")
  })));

  console.log("\n=== TRAINING LOG ===");
  console.table(
    model.getLogs.slice(0, 10).map(log => ({
      epoch: log.epoch,
      weights: log.weights
        .map((w, i) => `${model.classes[i]}: [${w.map(v => v.toFixed(2)).join(", ")}]`)
        .join(" | ")
    }))
  );

  console.log("\n=== TEST PREDICTIONS ===");

  const testPoints = [
    [1, 1.8, 2.2],   // likely A
    [1, 3.8, 3.2],   // likely B
    [1, 6.9, 6.7],   // likely C
    [1, 5.2, 5.0],   // ambiguous (B/C boundary)
    [1, 2.9, 2.9],   // ambiguous (A/B boundary)
  ];

  testPoints.forEach((x, i) => {
    const pred = model.predict(x);
    console.log(`Test ${i + 1}: prediction = ${pred}`);
  });

} catch (error) {
  console.error("\nError during training:");
  console.error(error.message);
}