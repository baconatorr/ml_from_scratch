function softplus(z) {
  return Math.log(1 + Math.exp(z));
}

function sigmoid(z) {
  return 1 / (1 + Math.exp(-z));
}

const data = [
  [-2, 4],
  [-1, 1],
  [0, 0],
  [1, 1],
  [2, 4]
];

let w1 = 0.1;
let b1 = 0.0;

let w2 = -0.1;
let b2 = 0.0;

let w3 = 0.1;
let w4 = 0.1;
let b3 = 0.0;

const learningRate = 0.01;
const epochs = 10000;

for (let epoch = 0; epoch < epochs; epoch++) {

  let totalLoss = 0;

  for (const [x, target] of data) {

      const z1 = w1 * x + b1;
      const z2 = w2 * x + b2;

      const sp1 = softplus(z1);
      const sp2 = softplus(z2);

      const y = w3 * sp1 + w4 * sp2 + b3;

      const error = y - target;
      const loss = 0.5 * error * error;

      totalLoss += loss;

      const dL_dy = error;

      const dL_dw3 = dL_dy * sp1;
      const dL_dw4 = dL_dy * sp2;
      const dL_db3 = dL_dy;

      const dL_dw1 = dL_dy * w3 * sigmoid(z1) * x;
      const dL_db1 = dL_dy * w3 * sigmoid(z1);

      const dL_dw2 = dL_dy * w4 * sigmoid(z2) * x;
      const dL_db2 = dL_dy * w4 * sigmoid(z2);

      w1 -= learningRate * dL_dw1;
      b1 -= learningRate * dL_db1;

      w2 -= learningRate * dL_dw2;
      b2 -= learningRate * dL_db2;

      w3 -= learningRate * dL_dw3;
      w4 -= learningRate * dL_dw4;
      b3 -= learningRate * dL_db3;
  }

  if (epoch % 1000 === 0) {
      console.log(`Epoch ${epoch}, Loss = ${totalLoss.toFixed(4)}`);
  }
}

console.log("\nTrained Parameters:");
console.log({
  w1, b1,
  w2, b2,
  w3, w4,
  b3
});

console.log("\nPredictions:");

for (const [x, target] of data) {

  const z1 = w1 * x + b1;
  const z2 = w2 * x + b2;

  const sp1 = softplus(z1);
  const sp2 = softplus(z2);

  const y = w3 * sp1 + w4 * sp2 + b3;

  console.log(
      `x=${x}, target=${target}, prediction=${y.toFixed(4)}`
  );
}