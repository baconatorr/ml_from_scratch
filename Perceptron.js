export default class Perceptron {
  constructor(data){
    this.data = data;
    this.n = data[0].length - 2;
    this.weights = new Array(this.n + 1).fill(0);
    this.updated = true;
    this.count = 1;
    this.logs = [];
    this.trained = false;

  } 

  static dotProduct(a, b) {
    let result = 0;
    for (let i = 0; i < a.length; i++) {
      result += a[i] * b[i];
    }
    return result;
  }

  predict(x) {
    return Perceptron.dotProduct(this.weights, x) >= 0 ? 1 : -1;
  }

  train(){
    while (this.updated) {
      this.logs.push({epoch: this.count, weights: [...this.weights]});

      this.updated = false;

      for (let i = 0; i < this.data.length; i++) {
        const row = this.data[i];
        const x = row.slice(0, this.n + 1); 
        const label = row[this.n + 1];

        const prediction = this.predict(x);

        if (prediction !== label) {
          this.updated = true;
          for (let j = 0; j < this.weights.length; j++) {
            this.weights[j] = this.weights[j] + label * x[j];
          }
        }
      }

      this.count++;
      if(this.count == 1000000){
        throw new Error("Training did not converge after 1,000,000 epochs. Data is likely not linearly seperable.");
      }
    }
    this.train = true;
  }

  get getLogs() {
    if(!this.trained){
      throw new Error("Model has not been trained yet. Call train() method before accessing logs.");
    }
    return this.logs;
  }

  get getWeights() {
    return this.weights;
  }

  get getEpochCount() {
    return this.count - 1;
  }
}  