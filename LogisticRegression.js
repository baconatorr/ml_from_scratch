export default class LogisticRegression {
  constructor(data, learningRate = 0.0001, totalEpochCount = 1000000){
    this.data = data;
    this.n = data[0].length - 2;
    this.weights = new Array(this.n + 1).fill(0);
    this.updated = true;
    this.count = 0;
    this.logs = [];
    this.trained = false;
    this.learningRate = learningRate;
    this.totalEpochCount = totalEpochCount;

  } 

  static dotProduct(a, b) {
    let result = 0;
    for (let i = 0; i < a.length; i++) {
      result += a[i] * b[i];
    }
    return result;
  }

  static sigmoid(z) {
    return 1 / (1 + Math.exp(-z));
  }

  predict(x) {
    return LogisticRegression.sigmoid(LogisticRegression.dotProduct(this.weights, x)) >= 0.5 ? 1 : 0;
  }

  train(){
    while(this.count < this.totalEpochCount){
      for (let i = 0; i < this.data.length; i++) {
        const row = this.data[i];
        const x = row.slice(0, this.n + 1); 
        const label = row[this.n + 1];
        
        const z = LogisticRegression.dotProduct(this.weights, x);
        const prediction = LogisticRegression.sigmoid(z);

        const error = prediction - label;
        for (let j = 0; j < this.weights.length; j++) {
          this.weights[j] = this.weights[j] - this.learningRate * (error) * x[j];
        }
      }
      
      this.count++;
      this.logs.push({
        epoch: this.count,
        weights: [...this.weights]
      });
    }
    this.trained = true;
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
    return this.count;
  }
}  