export default class SoftmaxRegression {
  constructor( data, learningRate = 0.0001, totalEpochCount = 1000000){
    this.data = data;
    this.n = data[0].length - 2;
    this.classes = [...new Set(data.map(row => row[this.n + 1]))];
    this.weights = Array.from(
      { length: this.classes.length },
      () => new Array(this.n + 1).fill(0)
    );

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

  static softmax(y) {
    const maxY = Math.max(...y);
    const expY = y.map(value => Math.exp(value - maxY));
    const sumExpY = expY.reduce((a, b) => a + b, 0);
    return expY.map(value => value / sumExpY);
  }

  predict(x) {
    const z = this.weights.map(w => SoftmaxRegression.dotProduct(w, x));
    const p = SoftmaxRegression.softmax(z);
    return this.classes[p.indexOf(Math.max(...p))];
  }

  train(){
    for(let epoch = 0; epoch < this.totalEpochCount; epoch++){
      for(let i = 0; i < this.data.length; i++){
        let row = this.data[i];
        let x = row.slice(0, this.n + 1);
        let label = row[this.n + 1];
        
        let z = [];
        for(let i = 0; i < this.weights.length; i++){
          z[i] = SoftmaxRegression.dotProduct(this.weights[i], x);
        }

        let p = SoftmaxRegression.softmax(z);
        
        for(let j = 0; j < this.weights.length; j++){
          const indicator = (this.classes[j] == label) ? 1 : 0;
          const error = p[j] - indicator;
          for(let k = 0; k < this.weights[j].length; k++){
            this.weights[j][k] -= this.learningRate*error*x[k];
          }
        }
      }
      this.count++;
      this.logs.push({
        epoch: this.count,
        weights: this.weights.map(w => [...w])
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