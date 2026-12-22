import { createRequire } from 'node:module';
import { setTimeout } from 'node:timers/promises';

const run = createRequire(import.meta.url)(process.argv[2]);
function batch() {
  for (let i = 0; i < 5000; ++i) run(1);
}
for (const mode of [0, 8, 16]) {
  run(mode);
  await Promise.all(Array.from({ length: 16 }, async () => {
    await setTimeout(1);
    try {
      batch();
      throw new Error('caught');
    } catch (e) {
      if (e.message !== 'caught') throw e;
      run(1);
    }
  }));
  run(-16 * 5001);
}
console.log('Node V8 passed');
