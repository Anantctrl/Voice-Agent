import http from "k6/http";
import { check, sleep } from "k6";
import { Rate, Trend } from "k6/metrics";

const BASE_URL = (__ENV.BASE_URL || "http://antigravity-service:8780").replace(/\/$/, "");
const BRIDGE_TOKEN = (__ENV.BRIDGE_TOKEN || "").trim();
const EXPECT_UNAVAILABLE = ["1", "true", "yes", "on"].includes(
  (__ENV.EXPECT_UNAVAILABLE || "0").toLowerCase(),
);
const EXPECT_BUSY = ["1", "true", "yes", "on"].includes(
  (__ENV.EXPECT_BUSY || "0").toLowerCase(),
);
const VUS = Number(__ENV.VUS || 5);
const DURATION = __ENV.DURATION || "30s";

const healthDurationMs = new Trend("health_duration_ms", true);
const askDurationMs = new Trend("ask_duration_ms", true);
const askOkRate = new Rate("ask_ok_rate");
const ask200Rate = new Rate("ask_200_rate");
const ask429Rate = new Rate("ask_429_rate");

export const options = {
  vus: VUS,
  duration: DURATION,
  thresholds: {
    health_duration_ms: ["p(95)<250"],
    ask_ok_rate: ["rate>0.95"],
    ...(EXPECT_UNAVAILABLE || EXPECT_BUSY ? {} : { http_req_failed: ["rate<0.05"], ask_200_rate: ["rate>0.95"] }),
  },
};

function authHeaders() {
  const headers = { "Content-Type": "application/json" };
  if (BRIDGE_TOKEN) {
    headers["X-Bridge-Token"] = BRIDGE_TOKEN;
  }
  return headers;
}

export default function () {
  // 1. Health check
  const h = http.get(`${BASE_URL}/health`, { tags: { endpoint: "health" } });
  healthDurationMs.add(h.timings.duration);
  check(h, {
    "health status 200": (r) => r.status === 200,
    "health ok=true": (r) => r.json("ok") === true,
  });

  // 2. Prometheus metrics endpoint
  const m = http.get(`${BASE_URL}/metrics`, { tags: { endpoint: "metrics" } });
  check(m, {
    "metrics status 200": (r) => r.status === 200,
    "metrics has gauge": (r) => r.body.includes("antigravity_cli_available"),
  });

  // 3. /ask request (accept 503 when EXPECT_UNAVAILABLE=1 and 429 when EXPECT_BUSY=1)
  const expectedCodes = [200];
  if (EXPECT_UNAVAILABLE) expectedCodes.push(503);
  if (EXPECT_BUSY) expectedCodes.push(429);
  const payload = JSON.stringify({ prompt: "Reply with only: OK", conversation_id: "" });
  const a = http.post(`${BASE_URL}/ask`, payload, {
    headers: authHeaders(),
    tags: { endpoint: "ask" },
    responseCallback: http.expectedStatuses(...expectedCodes),
  });
  askDurationMs.add(a.timings.duration);
  const askOk = expectedCodes.includes(a.status);
  askOkRate.add(askOk);
  ask200Rate.add(a.status === 200);
  ask429Rate.add(a.status === 429);
  check(a, {
    "ask status accepted": () => askOk,
  });

  sleep(0.3);
}
