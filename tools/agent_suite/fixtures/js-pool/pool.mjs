// Public API used by the import job. A task is a zero-argument function.
export async function runPool(tasks, limit) {
  const results = [];
  await Promise.all(tasks.map(async task => {
    results.push(await task());
  }));
  return results;
}
