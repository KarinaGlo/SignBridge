// Ejaan jari: "J","O","J","O" -> satu kata "JOJO", disetor saat tangan turun / jeda / tombol.
import test from "node:test";
import assert from "node:assert/strict";
import { SpellingBuffer } from "../../web/js/spelling.js";

function mk() {
  const commits = [];
  const b = new SpellingBuffer({ wordPauseMs: 2000, handDownCommitMs: 700, onCommit: (w, r) => commits.push([w, r]) });
  return { b, commits };
}

test("huruf dikumpulkan, tidak disetor selama masih mengeja", () => {
  const { b, commits } = mk();
  let t = 0;
  for (const L of "JOJO") { b.push(L, t); for (let k = 0; k < 10; k++) b.tick((t += 100), true); }
  assert.equal(b.word, "JOJO");
  assert.equal(commits.length, 0);
});

test("tangan turun 0,7 dtk -> kata disetor sekali", () => {
  const { b, commits } = mk();
  "JOJO".split("").forEach((L, i) => b.push(L, i * 900));
  let t = 2700;
  for (let k = 0; k < 6; k++) b.tick((t += 100), false);
  assert.equal(commits.length, 0);                       // baru 0,5 dtk sejak tangan hilang
  b.tick((t += 300), false);
  assert.deepEqual(commits, [["JOJO", "hand_down"]]);
  assert.equal(b.word, "");
  b.tick((t += 5000), false);
  assert.equal(commits.length, 1);                       // tidak disetor ulang
});

test("tangan sempat hilang sebentar (tracking) tidak memotong kata", () => {
  const { b, commits } = mk();
  b.push("J", 0);
  b.tick(100, false); b.tick(300, false); b.tick(400, true);
  b.push("O", 500); b.tick(1000, false); b.tick(1100, true);
  assert.equal(commits.length, 0);
  assert.equal(b.word, "JO");
});

test("jeda tanpa huruf baru -> disetor walau tangan masih naik", () => {
  const { b, commits } = mk();
  b.push("A", 0); b.push("N", 500); b.push("N", 1500); b.push("A", 2400);
  b.tick(4300, true);
  assert.equal(commits.length, 0);
  b.tick(4400, true);
  assert.deepEqual(commits, [["ANNA", "pause"]]);
});

test("tombol & hapus", () => {
  const { b, commits } = mk();
  b.push("B", 0); b.push("X", 10); b.backspace(); b.push("U", 20);
  assert.equal(b.commit("manual"), "BU");
  assert.equal(b.commit("manual"), "");
  assert.deepEqual(commits, [["BU", "manual"]]);
});

test("huruf liar saat tangan turun tidak menunda setoran kata", () => {
  const { b, commits } = mk();
  b.push("J", 0); b.push("O", 800);
  b.tick(1000, false);            // tangan mulai turun
  b.push("K", 1200);              // huruf liar dari tangan yang sedang turun
  b.tick(1500, false);
  assert.equal(commits.length, 0);
  b.tick(1750, false);            // 0,75 dtk sejak tangan hilang
  assert.equal(commits.length, 1);
});
