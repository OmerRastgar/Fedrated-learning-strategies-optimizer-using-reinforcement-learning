#include <WiFi.h>
#include <HTTPClient.h>
#include <math.h>
#include <Wire.h>

const char* WIFI_SSID   = "Cybergaar";
const char* WIFI_PASS   = "curedata4low";
const char* SERVER_IP   = "10.219.84.92";
const int   SERVER_PORT = 5000;
const char* CLIENT_ID   = "esp32-node-A";

// ── MODE: set before flashing ─────────────────────────────────────────────
// 0 = TRAINING  — collect samples for ALL 4 classes in one session, train, upload
// 1 = INFERENCE — download trained model, classify live sensor data
#define MODE 1

// Number of samples collected per class in a training session.
// Total training samples per round = 4 * SAMPLES_PER_CLASS
#define SAMPLES_PER_CLASS 40

// MPU6050 I2C address
#define MPU6050_ADDR 0x68

#define INPUT_DIM     9
#define HIDDEN1      16
#define HIDDEN2       8
#define OUTPUT_DIM    4
#define TOTAL_WEIGHTS 332

float W1[INPUT_DIM][HIDDEN1], b1[HIDDEN1];
float W2[HIDDEN1][HIDDEN2],   b2[HIDDEN2];
float W3[HIDDEN2][OUTPUT_DIM],b3[OUTPUT_DIM];
int current_round = 0;



void flattenWeights(float* flat) {
  int idx = 0;
  for (int i = 0; i < INPUT_DIM; i++)
    for (int j = 0; j < HIDDEN1; j++) flat[idx++] = W1[i][j];
  for (int j = 0; j < HIDDEN1; j++) flat[idx++] = b1[j];
  for (int i = 0; i < HIDDEN1; i++)
    for (int j = 0; j < HIDDEN2; j++) flat[idx++] = W2[i][j];
  for (int j = 0; j < HIDDEN2; j++) flat[idx++] = b2[j];
  for (int i = 0; i < HIDDEN2; i++)
    for (int j = 0; j < OUTPUT_DIM; j++) flat[idx++] = W3[i][j];
  for (int j = 0; j < OUTPUT_DIM; j++) flat[idx++] = b3[j];
}

void unflattenWeights(float* flat) {
  int idx = 0;
  for (int i = 0; i < INPUT_DIM; i++)
    for (int j = 0; j < HIDDEN1; j++) W1[i][j] = flat[idx++];
  for (int j = 0; j < HIDDEN1; j++) b1[j] = flat[idx++];
  for (int i = 0; i < HIDDEN1; i++)
    for (int j = 0; j < HIDDEN2; j++) W2[i][j] = flat[idx++];
  for (int j = 0; j < HIDDEN2; j++) b2[j] = flat[idx++];
  for (int i = 0; i < HIDDEN2; i++)
    for (int j = 0; j < OUTPUT_DIM; j++) W3[i][j] = flat[idx++];
  for (int j = 0; j < OUTPUT_DIM; j++) b3[j] = flat[idx++];
}

bool parseModelResponse(const String& payload, int& round_out, float* weights_out) {
  int ri = payload.indexOf("\"round\":");
  if (ri < 0) return false;
  round_out = payload.substring(ri + 8).toInt();
  int start = payload.indexOf("\"weights\":[");
  if (start < 0) return false;
  start = payload.indexOf('[', start) + 1;
  int end = payload.indexOf(']', start);
  if (end < 0) return false;
  String arr = payload.substring(start, end);
  int idx = 0, pos = 0;
  while (idx < TOTAL_WEIGHTS && pos < (int)arr.length()) {
    int comma = arr.indexOf(',', pos);
    String token = (comma < 0) ? arr.substring(pos) : arr.substring(pos, comma);
    token.trim();
    weights_out[idx++] = token.toFloat();
    if (comma < 0) break;
    pos = comma + 1;
  }
  return (idx == TOTAL_WEIGHTS);
}

// ── Activity class labels ─────────────────────────────────────────────────
const char* CLASS_NAMES[4] = {"STILL", "WALKING", "SHAKING", "TAPPING"};

void initMPU6050() {
  Wire.begin(21, 22);  // SDA=21, SCL=22 on ESP32
  Wire.setClock(400000);  // 400kHz I2C
  
  // Wake up MPU6050
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(0x6B);  // PWR_MGMT_1 register
  Wire.write(0x00);  // Clear sleep bit
  Wire.endTransmission(true);
  
  // Set accelerometer range: ±2g (0x00)
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(0x1C);  // ACCEL_CONFIG register
  Wire.write(0x00);  // ±2g
  Wire.endTransmission(true);
  
  // Set gyroscope range: ±250°/s (0x00)
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(0x1B);  // GYRO_CONFIG register
  Wire.write(0x00);  // ±250°/s
  Wire.endTransmission(true);
  
  // Set DLPF to ~44Hz bandwidth for smoother readings
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(0x1A);  // CONFIG register
  Wire.write(0x03);  // DLPF_CFG = 3
  Wire.endTransmission(true);
  
  Serial.println("[MPU6050] Initialized (±2g, ±250°/s)");
}

bool readMPU6050(float* s) {
  int16_t ax, ay, az, gx, gy, gz;
  
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(0x3B);  // Starting register for accel data
  Wire.endTransmission(false);
  Wire.requestFrom((uint8_t)MPU6050_ADDR, (uint8_t)14, (uint8_t)true);
  
  if (Wire.available() < 14) return false;
  
  ax = (Wire.read() << 8) | Wire.read();
  ay = (Wire.read() << 8) | Wire.read();
  az = (Wire.read() << 8) | Wire.read();
  Wire.read(); Wire.read();  // Skip temperature
  gx = (Wire.read() << 8) | Wire.read();
  gy = (Wire.read() << 8) | Wire.read();
  gz = (Wire.read() << 8) | Wire.read();
  
  // Normalize to match training format
  // Accel: ±2g range -> raw/16384 for g, then scale to match original (raw/4096)
  s[0] = ax / 4096.0f;
  s[1] = ay / 4096.0f;
  s[2] = az / 4096.0f;
  // Gyro: ±250°/s range -> raw/131 for °/s, then scale to match original
  s[3] = gx / 131.072f / 250.0f;
  s[4] = gy / 131.072f / 250.0f;
  s[5] = gz / 131.072f / 250.0f;
  // No temp/humidity/light from MPU6050, set to 0
  s[6] = 0;
  s[7] = 0;
  s[8] = 0;
  
  return true;
}

// Xavier weight init using ESP32 hardware RNG — guarantees non-zero weights
// even if the server is unreachable. downloadModel() overwrites if it succeeds.
void initWeightsLocal() {
  auto xav = [](int fan_in, int fan_out) -> float {
    float limit = sqrtf(6.0f / (fan_in + fan_out));
    return ((float)((int32_t)esp_random() % 2001 - 1000) / 1000.0f) * limit;
  };
  for (int i = 0; i < INPUT_DIM; i++)
    for (int j = 0; j < HIDDEN1; j++) W1[i][j] = xav(INPUT_DIM, HIDDEN1);
  for (int j = 0; j < HIDDEN1; j++) b1[j] = 0;
  for (int i = 0; i < HIDDEN1; i++)
    for (int j = 0; j < HIDDEN2; j++) W2[i][j] = xav(HIDDEN1, HIDDEN2);
  for (int j = 0; j < HIDDEN2; j++) b2[j] = 0;
  for (int i = 0; i < HIDDEN2; i++)
    for (int j = 0; j < OUTPUT_DIM; j++) W3[i][j] = xav(HIDDEN2, OUTPUT_DIM);
  for (int j = 0; j < OUTPUT_DIM; j++) b3[j] = 0;
  Serial.println("[FL] Weights initialized locally (Xavier)");
}

inline float relu(float x) { return x > 0 ? x : 0; }

// Softmax at the output layer so the network produces a probability distribution.
void forward(const float* x, float* h1, float* h2, float* out) {
  for (int j = 0; j < HIDDEN1; j++) {
    float s = b1[j];
    for (int i = 0; i < INPUT_DIM; i++) s += x[i] * W1[i][j];
    h1[j] = relu(s);
  }
  for (int j = 0; j < HIDDEN2; j++) {
    float s = b2[j];
    for (int i = 0; i < HIDDEN1; i++) s += h1[i] * W2[i][j];
    h2[j] = relu(s);
  }
  float sum_exp = 0;
  for (int j = 0; j < OUTPUT_DIM; j++) {
    float s = b3[j];
    for (int i = 0; i < HIDDEN2; i++) s += h2[i] * W3[i][j];
    out[j] = expf(s);
    sum_exp += out[j];
  }
  for (int j = 0; j < OUTPUT_DIM; j++) out[j] /= sum_exp;
}

// Run forward pass and return the predicted class index.
int infer(const float* x) {
  float h1[HIDDEN1], h2[HIDDEN2], out[OUTPUT_DIM];
  forward(x, h1, h2, out);
  int best = 0;
  for (int j = 1; j < OUTPUT_DIM; j++)
    if (out[j] > out[best]) best = j;
  return best;
}

void sgd_step(const float* x, const float* target, float lr = 0.01f) {
  float h1[HIDDEN1], h2[HIDDEN2], out[OUTPUT_DIM];
  forward(x, h1, h2, out);
  float dout[OUTPUT_DIM];
  // Cross-entropy + softmax combined gradient: dL/d(logit_j) = softmax_j - y_j
  for (int j = 0; j < OUTPUT_DIM; j++)
    dout[j] = out[j] - target[j];
  float dh2[HIDDEN2] = {};
  for (int i = 0; i < HIDDEN2; i++) {
    for (int j = 0; j < OUTPUT_DIM; j++) {
      W3[i][j] -= lr * dout[j] * h2[i];
      dh2[i]   += dout[j] * W3[i][j];
    }
  }
  for (int j = 0; j < OUTPUT_DIM; j++) b3[j] -= lr * dout[j];
  for (int i = 0; i < HIDDEN2; i++) dh2[i] = (h2[i] > 0) ? dh2[i] : 0;
  float dh1[HIDDEN1] = {};
  for (int i = 0; i < HIDDEN1; i++) {
    for (int j = 0; j < HIDDEN2; j++) {
      W2[i][j] -= lr * dh2[j] * h1[i];
      dh1[i]   += dh2[j] * W2[i][j];
    }
  }
  for (int j = 0; j < HIDDEN2; j++) b2[j] -= lr * dh2[j];
  for (int i = 0; i < HIDDEN1; i++) dh1[i] = (h1[i] > 0) ? dh1[i] : 0;
  for (int i = 0; i < INPUT_DIM; i++)
    for (int j = 0; j < HIDDEN1; j++)
      W1[i][j] -= lr * dh1[j] * x[i];
  for (int j = 0; j < HIDDEN1; j++) b1[j] -= lr * dh1[j];
}

void downloadModel() {
  HTTPClient http;
  String url = String("http://") + SERVER_IP + ":" + SERVER_PORT + "/model";
  http.begin(url);
  if (http.GET() != 200) { http.end(); Serial.println("[FL] GET failed"); return; }
  String payload = http.getString();
  http.end();
  float flat[TOTAL_WEIGHTS];
  if (parseModelResponse(payload, current_round, flat)) {
    unflattenWeights(flat);
    Serial.printf("[FL] Model downloaded (round %d)\n", current_round);
  } else {
    Serial.println("[FL] Model parse failed");
  }
}

void uploadWeights(int n_samples) {
  float flat[TOTAL_WEIGHTS];
  flattenWeights(flat);
  String body = "{\"client_id\":\"";
  body += CLIENT_ID;
  body += "\",\"round\":";
  body += String(current_round);
  body += ",\"n_samples\":";
  body += String(n_samples);
  body += ",\"weights\":[";
  for (int i = 0; i < TOTAL_WEIGHTS; i++) {
    body += String(flat[i], 6);
    if (i < TOTAL_WEIGHTS - 1) body += ",";
  }
  body += "]}";
  HTTPClient http;
  String url = String("http://") + SERVER_IP + ":" + SERVER_PORT + "/update";
  http.begin(url);
  http.addHeader("Content-Type", "application/json");
  int code = http.POST(body);
  http.end();
  Serial.printf("[FL] Upload %s\n", code == 200 ? "OK ✓" : "FAILED ✗");
}



#define LOCAL_EPOCHS 15
float samples[4][SAMPLES_PER_CLASS][INPUT_DIM];  // samples[class][idx][feature]

// Helper: read one sample from BLE characteristics into s[INPUT_DIM].
// Returns false if the read was invalid (accel magnitude too low → failed read).
const char* PHASE_HINTS[4] = {
  "place MPU6050 FLAT on table and don't touch it",
  "pick up and WALK around with it",
  "SHAKE it vigorously",
  "TAP it hard against your palm or desk"
};

bool trainModel() {
  downloadModel();

  // ── Phase-based collection: one phase per activity class ────────────────
  for (int c = 0; c < 4; c++) {
    Serial.printf("\n[Phase %d/4] %s — %s\n", c+1, CLASS_NAMES[c], PHASE_HINTS[c]);
    Serial.println("  Get ready...");
    for (int k = 5; k > 0; k--) {
      Serial.printf("  %d...\n", k);
      delay(1000);
    }
    Serial.printf("[Phase %d/4] COLLECTING %s now!\n", c+1, CLASS_NAMES[c]);

    int got = 0;
    while (got < SAMPLES_PER_CLASS) {
      float s[INPUT_DIM];
      if (readMPU6050(s)) {
        float amag = sqrtf(s[0]*s[0] + s[1]*s[1] + s[2]*s[2]);
        if (amag >= 0.1f) {
          memcpy(samples[c][got], s, sizeof(s));
          got++;
          Serial.printf("  [%d/%d] A:%.2f %.2f %.2f  G:%.2f %.2f %.2f\n",
            got, SAMPLES_PER_CLASS, s[0], s[1], s[2], s[3], s[4], s[5]);
        }
      }
      delay(200);
    }
    Serial.printf("[Phase %d/4] %s collection done (%d samples)\n", c+1, CLASS_NAMES[c], got);
  }

  // ── Train on all 4 classes together (round-robin) ───────────────────────
  Serial.println("\n[FL] Training on all 4 classes (round-robin)...");
  for (int epoch = 0; epoch < LOCAL_EPOCHS; epoch++) {
    float loss = 0;
    for (int i = 0; i < SAMPLES_PER_CLASS; i++) {
      for (int c = 0; c < 4; c++) {
        float target[OUTPUT_DIM] = {};
        target[c] = 1.0f;
        sgd_step(samples[c][i], target);
        float h1[HIDDEN1], h2[HIDDEN2], out[OUTPUT_DIM];
        forward(samples[c][i], h1, h2, out);
        loss -= logf(out[c] + 1e-7f);
      }
    }
    Serial.printf("  Epoch %d  loss=%.4f\n", epoch+1, loss / (SAMPLES_PER_CLASS * 4));
  }

  uploadWeights(SAMPLES_PER_CLASS * 4);

  // ── Training accuracy ──────────────────────────────────────────────────
  int total = SAMPLES_PER_CLASS * 4, correct = 0;
  int per_class_correct[4] = {};
  for (int c = 0; c < 4; c++) {
    for (int i = 0; i < SAMPLES_PER_CLASS; i++) {
      int pred = infer(samples[c][i]);
      if (pred == c) { correct++; per_class_correct[c]++; }
    }
  }
  Serial.printf("\n[FL] Training accuracy: %d/%d (%.1f%%)\n",
    correct, total, 100.0f * correct / total);
  for (int c = 0; c < 4; c++)
    Serial.printf("  %-8s  %d/%d (%.0f%%)\n",
      CLASS_NAMES[c], per_class_correct[c], SAMPLES_PER_CLASS,
      100.0f * per_class_correct[c] / SAMPLES_PER_CLASS);

  return true;
}

// ── Inference mode: download model, classify live samples ─────────────────
void runInference() {
  downloadModel();
  Serial.println("[Infer] Live classification — move the MPU6050:");

  while (true) {
    float s[INPUT_DIM] = {};
    if (!readMPU6050(s)) { delay(100); continue; }

    float amag = sqrtf(s[0]*s[0] + s[1]*s[1] + s[2]*s[2]);
    if (amag < 0.1f) { delay(100); continue; }

    float h1[HIDDEN1], h2[HIDDEN2], out[OUTPUT_DIM];
    forward(s, h1, h2, out);
    int pred = 0;
    for (int j = 1; j < OUTPUT_DIM; j++)
      if (out[j] > out[pred]) pred = j;

    Serial.printf("  → %-8s  conf=%.1f%%   [STILL=%.0f%% WALKING=%.0f%% SHAKING=%.0f%% TAPPING=%.0f%%]\n",
      CLASS_NAMES[pred], out[pred]*100.0f,
      out[0]*100.0f, out[1]*100.0f, out[2]*100.0f, out[3]*100.0f);

    delay(300);
  }
}

bool training_done = false;

void setup() {
  Serial.begin(115200);
  delay(1000);
  
  // Initialize MPU6050
  initMPU6050();
  
  // Connect to WiFi
  Serial.printf("[WiFi] Connecting to '%s'\n", WIFI_SSID);
  WiFi.disconnect(true);
  delay(100);
  WiFi.mode(WIFI_STA);
  delay(100);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 60) { 
    delay(500); 
    Serial.print(".");
    attempts++;
    if (attempts % 10 == 0) {
      Serial.printf("\n[WiFi] Status: %d (attempt %d)\n", WiFi.status(), attempts);
    }
  }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("\n[WiFi] Connected: %s\n", WiFi.localIP().toString().c_str());
  } else {
    Serial.printf("\n[WiFi] FAILED to connect (status=%d)\n", WiFi.status());
  }
  
  initWeightsLocal();
  
#if MODE == 0
  Serial.println("[Mode] TRAINING — will collect all 4 classes in one session");
  trainModel();
  training_done = true;
  Serial.println("\n✓ Training complete! Switch to MODE 1 and reflash for inference.");
#else
  Serial.println("[Mode] INFERENCE");
  runInference();
#endif
}

void loop() {
  // Nothing to do — setup() runs everything
  delay(1000);
}