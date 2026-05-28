const tf = require('@tensorflow/tfjs');

const pedra = [1, 0, 0];
const papel = [0, 1, 0];
const tesoura = [0, 0, 1];

const nomes = ['pedra', 'papel', 'tesoura'];

// Definindo o modelo
const model = tf.sequential();
model.add(tf.layers.dense({ inputShape: [6], units: 8, activation: 'relu' }));
model.add(tf.layers.dense({ units: 3, activation: 'softmax' }));

// Compilando o modelo
model.compile({ optimizer: 'adam', loss: 'categoricalCrossentropy', metrics: ['accuracy'] });

// Definindo os dados de treinamento
const xs = tf.tensor2d([
  [...pedra, ...papel], // pedra vs papel   → papel ganha
  [...pedra, ...tesoura], // pedra vs tesoura → pedra ganha
  [...papel, ...pedra], // papel vs pedra   → papel ganha
  [...papel, ...tesoura], // papel vs tesoura → tesoura ganha
  [...tesoura, ...pedra], // tesoura vs pedra → pedra ganha
  [...tesoura, ...papel], // tesoura vs papel → tesoura ganha
]);

const ys = tf.tensor2d([papel, pedra, papel, tesoura, pedra, tesoura]);

// Treinando o modelo
model
  .fit(xs, ys, {
    epochs: 10,
    callbacks: {
      onEpochEnd: (epoch, logs) =>
        console.log(`Epoch ${epoch}: loss = ${logs.loss}, accuracy = ${logs.acc}`),
    },
  })
  .then(() => {
    const testes = [
      { entrada: [...pedra, ...tesoura], desc: 'pedra vs tesoura' },
      { entrada: [...tesoura, ...papel], desc: 'tesoura vs papel' },
      { entrada: [...papel, ...pedra], desc: 'papel vs pedra' },
      { entrada: [...pedra, ...papel], desc: 'pedra vs papel' },
    ];

    Promise.all(
      testes.map(({ entrada, desc }) =>
        model
          .predict(tf.tensor2d([entrada]))
          .array()
          .then((arr) => {
            const idx = arr[0].indexOf(Math.max(...arr[0]));
            console.log(`${desc} → ${nomes[idx]}`);
          })
      )
    );
  });
