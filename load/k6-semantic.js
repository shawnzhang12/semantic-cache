import http from 'k6/http';
import { check, sleep } from 'k6';

export const options = {
  vus: __ENV.VUS ? Number(__ENV.VUS) : 20,
  duration: __ENV.DURATION || '60s',
};

const url = 'http://host.docker.internal:3000/api/query';
const headers = { 'Content-Type': 'application/json' };

// Evergreen (should turn into semantic hits once warmed)
const FR_PARAS = [
  "What is the capital of France?",
  "Which city is the capital of France?",
  "Name France's capital.",
  "WHAT is the Capital of france?",
  "What   is the capital of France ?",
  "France's main capital city is?",
  "¿Cuál es la capital de Francia?",
  "Quelle est la capitale de la France ?",
  "capitale de la france ?",
  "La capital de Francia es…?",
  "Capital city for France?",
  "Paris is the capital of which country?",
  "The capital city of FR is?",
  "What’s the capital in France called?",
  "France — capital?",
  "Tell me France capital pls",
  "Frnce capital?" // typo on purpose
];

// Other evergreen (likely misses on first run, will be cached later)
const OTHER_EG = [
  "Who wrote The Odyssey?",
  "What is 2+2?",
  "What's two plus two?",
  "What is the capital of Germany?",
  "Name Italy’s capital.",
  "Capital of Spain?",
  "What’s the tallest mountain in Africa?"
];

// Time-sensitive (classified as time_sensitive → no semantic store in your code)
const TIME_SENSITIVE = [
  "What's the weather in Toronto today?",
  "Current NVDA stock price",
  "Latest USD to CAD exchange rate",
  "Breaking news about Apple",
  "What is the price of Bitcoin now?"
];

// Mix them so you get both hits and misses
const QUERIES = [...FR_PARAS, ...OTHER_EG, ...TIME_SENSITIVE];

export default function () {
  const q = QUERIES[Math.floor(Math.random() * QUERIES.length)];

  // 10% of requests deliberately bypass cache (forceRefresh)
  const force = Math.random() < 0.10;

  const res = http.post(url, JSON.stringify({ query: q, forceRefresh: force }), { headers });

  check(res, {
    'status 200': r => r.status === 200,
    'has response': r => !!r.body,
  });

  // tiny think time; adjust for higher RPS
  sleep(0.05);
}