import { SerialPort, ReadlineParser } from "serialport";
import { WebSocketServer, WebSocket } from "ws";

// Matches the board's Serial.begin(115200) in gesture_classifier.ino.
const SERIAL_PATH = process.env.SERIAL_PORT ?? "/dev/cu.usbmodem101";
const BAUD_RATE = Number(process.env.BAUD_RATE ?? 115200);
const WS_PORT = Number(process.env.WS_PORT ?? 8080);

interface Prediction {
  gesture: string;
  scores: Record<string, number>;
  ts: number;
}

function isPrediction(value: unknown): value is Prediction {
  return (
    typeof value === "object" &&
    value !== null &&
    typeof (value as Prediction).gesture === "string" &&
    typeof (value as Prediction).scores === "object" &&
    typeof (value as Prediction).ts === "number"
  );
}

const port = new SerialPort({ path: SERIAL_PATH, baudRate: BAUD_RATE });
const parser = port.pipe(new ReadlineParser({ delimiter: "\r\n" }));

port.on("error", (err) => {
  console.error(`[serial] ${err.message}`);
});

const wss = new WebSocketServer({ port: WS_PORT });
console.log(`[ws] listening on ws://localhost:${WS_PORT}`);
console.log(`[serial] reading ${SERIAL_PATH} @ ${BAUD_RATE} baud`);

parser.on("data", (line: string) => {
  let parsed: unknown;
  try {
    parsed = JSON.parse(line);
  } catch {
    // Boot/log lines from the board (e.g. "Model initialization done.")
    // aren't JSON — just surface them and move on.
    console.log(`[serial] ${line}`);
    return;
  }

  if (!isPrediction(parsed)) {
    console.warn(`[serial] unexpected payload shape: ${line}`);
    return;
  }

  const payload = JSON.stringify(parsed);
  for (const client of wss.clients) {
    if (client.readyState === WebSocket.OPEN) {
      client.send(payload);
    }
  }
});
