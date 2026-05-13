import LinearRegression from "./LinearRegression.js";

// Simple linear dataset: y = 3x+5
const data1d = [
  [1, 0, 5],   // y = 1
  [1, 1, 8],   // y = 3
  [1, 2, 11],   // y = 5
  [1, 3, 14],   // y = 7
  [1, 4, 17],   // y = 9
];

// 2D dataset: y = 3x1 + 2x2 + 1
const data2d = [
  [1, 1, 1, 6],   // 3*1 + 2*1 + 1 = 6
  [1, 2, 1, 9],
  [1, 1, 2, 8],
  [1, 2, 2, 11],
  [1, 3, 1, 12],
  [1, 1, 3, 10],
];

try {
  const model = new LinearRegression(data1d, 0.01, 500000);
  model.train();

  console.log("\n=== TRAINING SUMMARY (LINEAR REGRESSION) ===");
  console.log(`Epochs: ${model.getEpochCount}`);

  console.log("\n=== FINAL WEIGHTS ===");
  console.table(model.getWeights.map((w, i) => ({
    index: i,
    weight: w.toFixed(4)
  })));

  console.log("\n=== TRAINING LOG ===");
  console.table(
    model.getLogs.slice(0, 10).map(log => ({
      epoch: log.epoch,
      weights: log.weights.map(w => w.toFixed(2)).join(", ")
    }))
  );

  // Test predictions
  console.log("\n=== TEST PREDICTIONS ===");

  const testPoints = [
    [1, 5, 1],  // expected ~ 3*5 + 2*1 + 1 = 18
    [1, 0, 0],  // expected ~ 1
    [1, 2, 3],  // expected ~ 3*2 + 2*3 + 1 = 13
  ];

  testPoints.forEach((x, i) => {
    const pred = model.predict(x);
    console.log(`Test ${i + 1}: prediction = ${pred.toFixed(4)}`);
  });

} catch (error) {
  console.error("\nError during training:");
  console.error(error.message);
}