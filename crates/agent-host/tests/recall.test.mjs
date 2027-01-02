// The parts of the memory that run in Node.js and find the records for a message. tests/agent_memory.rs runs this.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const COMMANDS = new URL("../src/extensions/commands/", import.meta.url);
const { judge, measured } = await import(new URL("built-in/memory/judge.ts", COMMANDS));
const { measure, CASES, RECORDS } = await import(new URL("built-in/memory/measure.ts", COMMANDS));
const { addRecall } = await import(new URL("built-in/memory/recall.ts", COMMANDS));
const { createLocalFiles, TAR } = await import(new URL("built-in/memory/local-files.ts", COMMANDS));
const { decisions } = await import(new URL("decisions.mjs", COMMANDS));
const { createLineProcess } = await import(new URL("line-process.mjs", COMMANDS));
const OF_PI = fileURLToPath(new URL("decisions-of-pi.mjs", COMMANDS));
const LOCAL_MODEL = fileURLToPath(new URL("built-in/memory/local-model.mjs", COMMANDS));

const never = new AbortController().signal;
const QUESTION = { instructions: "Does it help?", criteria: { true: "It helps", false: "It does not" } };

function makeFolder(t) {
  const folder = mkdtempSync(join(tmpdir(), "circus-recall-"));
  t.after(() => rmSync(folder, { recursive: true, force: true }));
  return folder;
}

/** Twenty records. The number in the summary is the probability that the model gives. */
const records = Array.from({ length: 20 }, (_, at) => ({ id: `m${at}`, summary: String(at / 20) }));
const readScores = async ({ state, questions }) =>
  Object.fromEntries(Object.keys(questions).map((name) => [name, Number(state.candidates[name])]));

const idsOf = (picked) => picked.map(({ id }) => id);

test("the records above the limit of the model come, the best first", async () => {
  const asked = { message: "Hello", reply: "", records };
  assert.deepEqual(await judge(readScores, { limit: 0.9, orders: 1 }, asked, never), [{ id: "m19", score: 0.95 }, { id: "m18", score: 0.9 }]);
  assert.deepEqual(idsOf(await judge(readScores, { limit: 0.85, orders: 3 }, asked, never)), ["m19", "m18", "m17"]);
  assert.deepEqual(idsOf(await judge(readScores, { limit: 0.5, orders: 1 }, { ...asked, records: [] }, never)), []);
});

test("the user moves the limit of the model and tells it a wish", async () => {
  const picked = async (more) => (await judge(readScores, { limit: 0.6, orders: 1 }, { message: "Hello", reply: "", records, ...more }, never)).length;
  assert.deepEqual([await picked({ strictness: "sure" }), await picked({}), await picked({ strictness: "more" })], [4, 8, 14]);

  const tasks = [];
  const decide = async (task) => {
    tasks.push(task);
    return {};
  };
  const known = [{ id: 1, summary: "The shop opens at nine", kind: "decision", date: "2026-12-24", catalog: "Shop" }];
  await judge(decide, { limit: 0.5, orders: 1 }, { message: "Hello", reply: "", records: known, wishes: " " }, never);
  await judge(decide, { limit: 0.5, orders: 1 }, { message: "Hello", reply: "", records: known, wishes: "Prefer decisions" }, never);
  const [plain, wished] = tasks.map(({ state, questions }) => ({ state, text: JSON.stringify([state, questions]) }));
  assert.ok(!plain.text.includes("userPreference") && !plain.text.includes("2026-12-24"), "the limits were measured without it");
  assert.equal(wished.state.userPreference, "Prefer decisions");
  assert.ok(Object.values(wished.state.candidates).includes("The shop opens at nine (decision, 2026-12-24, catalog Shop)"));
});

test("a record that is judged several times has the mean of its scores", async () => {
  let count = 0;
  const decide = async ({ questions }) => {
    const score = [1, 0.4][count++];
    return Object.fromEntries(Object.keys(questions).map((name) => [name, score]));
  };
  const one = { message: "Hello", reply: "", records: records.slice(0, 1) };
  assert.deepEqual(idsOf(await judge(decide, { limit: 0.75, orders: 2 }, one, never)), []);
  count = 0;
  assert.deepEqual(idsOf(await judge(decide, { limit: 0.65, orders: 2 }, one, never)), ["m0"]);
});

test("each request has the same number of records, also when the memory has only a few", async () => {
  for (const count of [1, 7, 8, 9]) {
    const sizes = new Set();
    const decide = async ({ questions }) => {
      sizes.add(Object.keys(questions).length);
      return Object.fromEntries(Object.keys(questions).map((name) => [name, 1]));
    };
    const few = records.slice(0, count);
    const found = await judge(decide, { limit: 0.5, orders: 1 }, { message: "Hello", reply: "", records: few }, never);
    assert.deepEqual([...sizes], [8]);
    assert.deepEqual(idsOf(found).sort(), few.map(({ id }) => id).sort());
  }
});

test("a record that the model refuses to judge does not come, and the others do", async () => {
  const decide = async (task) => {
    const scores = await readScores(task);
    return Object.fromEntries(Object.entries(scores).filter(([, score]) => score !== 0.9));
  };
  const asked = { message: "Hello", reply: "", records };
  assert.deepEqual(idsOf(await judge(decide, { limit: 0.85, orders: 1 }, asked, never)), ["m19", "m17"]);
});

test("a request that fails ends the others", async () => {
  const signals = [];
  const decide = (_, signal) => {
    signals.push(signal);
    if (signals.length === 1) return Promise.reject(new Error("down"));
    return new Promise((_, reject) => signal.addEventListener("abort", () => reject(signal.reason)));
  };
  await assert.rejects(judge(decide, { limit: 0.5, orders: 1 }, { message: "Hello", reply: "", records }, never), /down/);
  assert.ok(signals.length > 1 && signals.every(({ aborted }) => aborted));
});

test("the known services have a model with a measured limit, and another version has none", async () => {
  for (const id of ["typesafe", "openrouter", "openai", "google", "pi:typesafe/jev-latest"]) {
    assert.ok(measured(await decisions.modelOf(id)), id);
  }
  assert.ok(measured("jev-latest") && measured("jev-1.14.0") && measured("typesafe/jev-1.14"));
  assert.equal(measured("jev-1.16"), undefined);
  assert.equal(measured("somebody/new-model"), undefined);
});

test("a model that nobody measured gets a limit that fits its numbers", async () => {
  const right = new Map(CASES.map(({ message, helps }) => [message, helps.map((id) => RECORDS[id])]));
  for (const [low, high] of [[0.1, 0.3], [0.5, 0.9], [0, 1]]) {
    const good = async ({ state, questions }) =>
      Object.fromEntries(
        Object.keys(questions).map((name) => [name, right.get(state.message).includes(state.candidates[name]) ? high : low]),
      );
    const { limit } = await measure(good, never);
    assert.ok(limit > low && limit < high, `${limit} is between ${low} and ${high}`);
  }
  const same = async ({ questions }) => Object.fromEntries(Object.keys(questions).map((name) => [name, 0.9]));
  await assert.rejects(measure(same, never), /wrong records/, "a model that says yes to everything");
});

/** Resolves when a part of the model is on the disk. */
async function partOfModelIn(folder) {
  const hasPart = () =>
    readdirSync(folder, { recursive: true }).some((name) => name.endsWith(".gguf.part") && statSync(join(folder, name)).size);
  while (!hasPart()) await new Promise((resolve) => setTimeout(resolve, 10));
}

/** A server with the model and the engine. With `dropWhen`, it drops the first connection in the middle of the model after this resolves. */
async function serveFiles(t, { dropWhen, wrong = false } = {}) {
  const folder = makeFolder(t);
  const name = process.platform === "win32" ? "llama-server.exe" : "llama-server";
  mkdirSync(join(folder, "build"));
  writeFileSync(join(folder, "build", name), "engine");
  execFileSync(TAR, ["-cf", join(folder, "engine.tar"), "-C", folder, "build"]);
  const contents = { "/engine.tar": readFileSync(join(folder, "engine.tar")), "/model": Buffer.alloc(200_000, "model") };
  const starts = [];
  const server = createServer(({ url, headers }, response) => {
    const content = contents[url];
    const start = Number(/^bytes=(\d+)-$/.exec(headers.range ?? "")?.[1] ?? 0);
    if (url === "/model") starts.push(start);
    const rest = wrong && url === "/model" ? Buffer.alloc(content.length, "other") : content.subarray(start);
    response.writeHead(start ? 206 : 200, { "content-length": rest.length });
    if (!dropWhen || url !== "/model" || starts.length > 1) return response.end(rest);
    response.write(rest.subarray(0, 100_000));
    dropWhen().then(() => response.destroy());
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  t.after(() => server.close());
  const describe = (path) => ({
    url: `http://127.0.0.1:${server.address().port}${path}`,
    sha256: createHash("sha256").update(contents[path]).digest("hex"),
    bytes: contents[path].length,
  });
  return { files: { model: describe("/model"), engine: describe("/engine.tar") }, model: contents["/model"], starts };
}

test("a download that stops goes on where it stopped, and the files come only once", async (t) => {
  const folder = makeFolder(t);
  const { files, model, starts } = await serveFiles(t, { dropWhen: () => partOfModelIn(folder) });
  const local = createLocalFiles(files, folder);
  assert.equal(local.progress().state, "missing");
  await assert.rejects(local.install());
  assert.equal(local.progress().state, "failed");

  const [installed] = await Promise.all([local.install(), local.install()]);
  assert.equal(local.progress().state, "ready");
  assert.deepEqual(readFileSync(installed.model), model);
  assert.equal(readFileSync(installed.engine, "utf8"), "engine");
  assert.equal(starts.length, 2);
  assert.ok(starts[1] > 0, "the second request asks only for the rest");

  assert.deepEqual(await createLocalFiles(files, folder).install(), installed, "after a new start of the core");
  assert.equal(starts.length, 2);
});

test("a file with another hash does not stay, and the next try loads it from the beginning", async (t) => {
  const { files, starts } = await serveFiles(t, { wrong: true });
  const local = createLocalFiles(files, makeFolder(t));
  await assert.rejects(local.install());
  assert.equal(local.progress().state, "failed");
  await assert.rejects(local.install());
  assert.deepEqual(starts, [0, 0]);
});

/** As llama-server, it refuses a text with too many tokens and half a letter. Here each byte is a token. */
const FAKE_ENGINE = `#!/usr/bin/env node
  const { createServer } = require("node:http");
  createServer(async (request, response) => {
    let body = "";
    for await (const chunk of request) body += chunk;
    if (!body) return response.end();
    const { input } = JSON.parse(body);
    const isGood = input.every((text) => text.isWellFormed() && Buffer.byteLength(text) <= 2048);
    response.writeHead(isGood ? 200 : 400);
    response.end(JSON.stringify({ data: input.map((_, index) => ({ index, embedding: [index] })) }));
  }).listen(process.argv[process.argv.indexOf("--port") + 1], "127.0.0.1");`;

const noShebang = process.platform === "win32" && "Windows starts no script by its first line";
test("the local model takes each text", { skip: noShebang }, async (t) => {
  const engine = join(makeFolder(t), "llama-server");
  writeFileSync(engine, FAKE_ENGINE, { mode: 0o755 });
  const local = createLineProcess(LOCAL_MODEL, { args: [engine, "model"] });
  t.after(() => local.end());
  const texts = ["Tea", "\ua015".repeat(1200), `a${"😀".repeat(1000)}`];
  for (const isMessage of [true, false]) {
    assert.deepEqual(await local.ask({ texts, isMessage }), { vectors: [[0], [1], [2]] });
  }
});

/** A Pi whose decision model refuses each question with the name `secret`, and never answers a slow one. */
const FAKE_PI = `
  export const ModelRuntime = {
    create: async () => ({
      getAvailableOfType: async (type) => [{ provider: "acme", id: "judge-1", name: "Judge", type }],
      classify: async (_, { state, questions }, { signal }) => {
        if (state.slow) await new Promise((_, reject) => signal.addEventListener("abort", () => reject(new Error("stopped"))));
        console.log("a library that prints");
        if (questions.secret) return { stopReason: "error", errorMessage: "The model refused to answer secret" };
        const answers = Object.keys(questions).map((name) => [name, { type: "bool", probability: 0.8 }]);
        return { stopReason: "stop", answers: Object.fromEntries(answers) };
      },
    }),
  };`;

/** The small file starts faster. A Pi without it has only the whole package. */
const FILES_OF_PI = {
  "the small file": { "dist/core/model-runtime.js": FAKE_PI, "dist/index.js": 'throw new Error("the whole Pi is slow")' },
  "the whole package": { "dist/index.js": FAKE_PI },
};

for (const [name, files] of Object.entries(FILES_OF_PI)) test(`the decision models of the installed Pi answer with its login, through ${name}`, async (t) => {
  const folder = makeFolder(t);
  mkdirSync(join(folder, "dist/core"), { recursive: true });
  writeFileSync(join(folder, "package.json"), '{ "type": "module" }');
  for (const [file, text] of Object.entries(files)) writeFileSync(join(folder, file), text);
  writeFileSync(join(folder, "cli.js"), "");
  writeFileSync(join(folder, "pi"), "");
  writeFileSync(join(folder, "pi.cmd"), '"%~dp0\\cli.js" %*');
  const path = process.env.PATH;
  process.env.PATH = folder + delimiter + path;
  t.after(() => (process.env.PATH = path));
  const pi = createLineProcess(OF_PI);
  t.after(() => pi.end());

  assert.deepEqual(await pi.ask({ list: true }), [{ provider: "acme", id: "judge-1", name: "Judge" }]);
  const task = { model: "acme/judge-1", state: {}, questions: { tea: QUESTION, secret: QUESTION } };
  assert.deepEqual(await pi.ask(task), { tea: 0.8 });
  await assert.rejects(pi.ask({ ...task, model: "acme/other" }), ({ kind }) => kind === "not_ready");

  const stop = new AbortController();
  const slow = pi.ask({ ...task, state: { slow: true } }, stop.signal);
  stop.abort(new Error("the user stopped it"));
  await assert.rejects(slow, /the user stopped it/);
  assert.deepEqual(await pi.ask(task), { tea: 0.8 }, "it goes on after a stop");
});

/** A home of its own, so that the test does not touch the keys of the user. */
function makeHome(t) {
  const folder = makeFolder(t);
  mkdirSync(join(folder, ".circus"));
  const { HOME, USERPROFILE } = process.env;
  Object.assign(process.env, { HOME: folder, USERPROFILE: folder });
  t.after(() => {
    for (const [name, value] of Object.entries({ HOME, USERPROFILE })) {
      if (value === undefined) delete process.env[name];
      else process.env[name] = value;
    }
  });
  return folder;
}

test("a key that does not work does not replace the one that is there", async (t) => {
  const folder = makeHome(t);
  writeFileSync(join(folder, ".circus/decisions-keys.json"), '{ "typesafe": { "plain": "good" } }');
  t.mock.method(globalThis, "fetch", async (_, { headers, body }) => {
    if (headers.authorization !== "Bearer good") return new Response("", { status: 401 });
    const names = Object.keys(JSON.parse(body).questions);
    return Response.json({ answers: Object.fromEntries(names.map((name) => [name, { noul: 0.7 }])) });
  });

  await assert.rejects(decisions.setKey("typesafe", "wrong"), ({ kind }) => kind === "service_failed");
  assert.deepEqual(await decisions.decide("typesafe", { state: {}, questions: { tea: QUESTION } }), { tea: 0.7 });
});

/**
 * A server with a decision model at this path. It refuses what the protocol does not have, and the question `secret`.
 * @param {{ protocol: string, path: string, key?: string }} options
 */
async function serveDecisions(t, { protocol, path, key }) {
  const asked = [];
  const answerTo = (body) => {
    const criteria = (question) => question.criteria;
    const readers = {
      systemone: () => Object.entries(body.questions).every(([, q]) => q.type === "noul" && criteria(q).true && criteria(q).false) && body.state,
      google: () => Object.entries(body.questions).every(([, q]) => q.type === "noul" && criteria(q).true_description && criteria(q).false_description) && JSON.parse(body.input),
      openai: () => body.questions.every((q) => q.type === "predicate" && !criteria(q) && q.instructions.includes("True means: ")) && JSON.parse(body.input),
    };
    if (!readers[protocol]()) return;
    if (protocol !== "openai") return { answers: Object.fromEntries(Object.keys(body.questions).map((name) => [name, { type: "noul", noul: 0.7 }])) };
    const answers = body.questions.map(({ name }) => (name === "secret" ? { name, type: "refusal" } : { name, type: "predicate", probability: 0.7 }));
    return { answers };
  };
  const server = createServer(async (request, response) => {
    let text = "";
    for await (const chunk of request) text += chunk;
    asked.push(request.url);
    const say = (status, body) => response.writeHead(status, { "content-type": "application/json" }).end(JSON.stringify(body));
    if (request.url !== path) return say(404, { error: { message: "no such page" } });
    const given = protocol === "google" ? request.headers["x-goog-api-key"] : request.headers.authorization?.replace("Bearer ", "");
    if (given !== key) return say(418, { error: { message: `this key is wrong: ${given}` } });
    const body = JSON.parse(text);
    const answer = body.model === "judge-1" && answerTo(body);
    return answer ? say(200, answer) : say(422, { detail: "the request is wrong" });
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  t.after(() => server.close());
  return { address: `http://127.0.0.1:${server.address().port}`, asked };
}

const PATHS = { systemone: "/v1/systemone", openai: "/v1/decisions", google: "/v1beta/decisions" };
const TASK = { state: { text: "Tea" }, questions: { tea: QUESTION } };

for (const [protocol, path] of Object.entries(PATHS)) test(`the user adds a model with the protocol ${protocol} and a key`, async (t) => {
  const folder = makeHome(t);
  const { address } = await serveDecisions(t, { protocol, path, key: "s3cret" });
  const draft = { name: "Judge", about: "Ours", address: address + path, protocol, model: "judge-1" };

  const failed = await decisions.saveOwn({ ...draft, key: "another" }).catch((error) => error);
  assert.equal(failed.kind, "service_failed");
  assert.ok(!failed.message.includes("another"), "the service told the key, and the message does not");
  const listOwn = async () => (await decisions.list()).filter(({ own }) => own);
  assert.deepEqual(await listOwn(), []);

  const id = await decisions.saveOwn({ ...draft, key: "s3cret" });
  assert.deepEqual(await decisions.decide(id, TASK), { tea: 0.7 });
  const [listed] = await listOwn();
  assert.deepEqual([listed.id, listed.name, listed.isReady, listed.own.hasKey, listed.own.about], [id, "Judge", true, true, "Ours"]);
  assert.ok(!JSON.stringify(await decisions.list()).includes("s3cret"));
  assert.ok(!readFileSync(join(folder, ".circus/decision-models.json"), "utf8").includes("s3cret"));

  assert.equal(await decisions.saveOwn({ ...draft, id, name: "Judge of Ada" }), id, "a change keeps the key");
  assert.deepEqual(await decisions.decide(id, TASK), { tea: 0.7 });
  assert.equal((await listOwn())[0].name, "Judge of Ada");

  await decisions.removeOwn(id);
  assert.deepEqual(await listOwn(), []);
  await assert.rejects(decisions.decide(id, TASK), ({ kind }) => kind === "not_found");
  assert.ok(!readFileSync(join(folder, ".circus/decisions-keys.json"), "utf8").includes(id));
});

test("a question that OpenAI refuses has no answer, and the others have one", async (t) => {
  makeHome(t);
  const { address } = await serveDecisions(t, { protocol: "openai", path: "/v1/decisions" });
  const id = await decisions.saveOwn({ name: "Judge", address, protocol: "openai", model: "judge-1" });
  assert.deepEqual(await decisions.decide(id, { ...TASK, questions: { tea: QUESTION, secret: QUESTION } }), { tea: 0.7 });
});

test("a server without a key works, with each form of its address", async (t) => {
  makeHome(t);
  const { address } = await serveDecisions(t, { protocol: "systemone", path: "/v1/systemone" });
  for (const form of ["", "/", "/v1", "/v1/", "/v1/systemone"]) {
    const id = await decisions.saveOwn({ name: "Local", address: address + form, protocol: "systemone", model: "judge-1" });
    assert.deepEqual(await decisions.decide(id, TASK), { tea: 0.7 }, form);
  }
  const draft = { name: "Local", address, protocol: "systemone", model: "judge-1" };
  await assert.rejects(decisions.saveOwn({ ...draft, address: `${address}/other/systemone` }), ({ kind }) => kind === "not_found");
  for (const wrong of [{ name: " " }, { model: "" }, { address: "localhost:80" }, { address: "file:///tmp" }, { protocol: "chat" }, { address: "https://example.com/?key=1" }]) {
    await assert.rejects(decisions.saveOwn({ ...draft, ...wrong }), ({ kind }) => kind === "bad_model", JSON.stringify(wrong));
  }
});

test("the memory measures a new model when the user chooses it, and only then", async (t) => {
  makeHome(t);
  const right = new Map(CASES.map(({ message, helps }) => [message, helps.map((id) => RECORDS[id])]));
  const messages = [];
  const answers = new Map();
  const model = { id: "own:1", model: "judge-1" };
  addRecall({
    answer: (question, run) => answers.set(question, (params) => run(params, never)),
    createLineProcess,
    decisions: {
      modelOf: async () => model.model,
      saveOwn: async () => model.id,
      async decide(_, { state, questions }) {
        messages.push(state.message);
        const helps = (name) => (right.get(state.message) ?? ["Tea is free"]).includes(state.candidates[name]);
        return Object.fromEntries(Object.keys(questions).map((name) => [name, helps(name) ? 0.3 : 0.1]));
      },
    },
  });
  const judgeTea = () => answers.get("judge")({ model: "own:1", message: "Tea?", reply: "", records: [{ id: 7, summary: "Tea is free" }] });

  await assert.rejects(judgeTea(), "nobody chose it");
  await answers.get("try")({ model: "own:1" });
  assert.ok(messages.length && messages.every((message) => right.has(message)), "no text of the user goes out");
  assert.deepEqual(idsOf((await judgeTea()).records), [7]);

  const count = messages.length;
  await answers.get("try")({ model: "own:1" });
  assert.ok(messages.length - count < count, "its limit is known");
  await answers.get("save")({});
  await assert.rejects(judgeTea(), "the user changed it");
});

test("a process rests after a time without a question and starts again with the next one", async (t) => {
  const script = join(makeFolder(t), "pid.mjs");
  const lines = new URL("line-process.mjs", COMMANDS).href;
  writeFileSync(script, `import { answerLines } from "${lines}"; answerLines(async ({ dies }) => dies ? process.exit(3) : process.pid);`);
  const child = createLineProcess(script, { restMs: 300 });
  t.after(() => child.end());
  const first = await child.ask({});
  assert.equal(await child.ask({}), first);
  const isGone = () => {
    try {
      return !process.kill(first, 0);
    } catch {
      return true;
    }
  };
  const until = Date.now() + 10_000;
  while (!isGone() && Date.now() < until) await new Promise((resolve) => setTimeout(resolve, 50));
  assert.ok(isGone());
  assert.notEqual(await child.ask({}), first);
  await assert.rejects(child.ask({ dies: true }));
  assert.ok(await child.ask({}));
});
