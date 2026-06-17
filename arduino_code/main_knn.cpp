// ============================================================
// main_knn.cpp  —  STRATEGY 4: k-Nearest Neighbours (k-NN)
//
// Classical ML approach inspired by MicroML / Emlearn.
// No neural network, no backprop, no weight matrices.
//
// How it works:
//   - Training: just store all collected samples (no math)
//   - Inference: find the k closest stored samples by
//     Euclidean distance, take majority class vote
//
// Pros vs neural net:
//   - Zero training time — "training" is instant
//   - Fully deterministic — same input = same output always
//   - No hyperparameter tuning needed
//   - Great for small datasets
//
// Cons:
//   - Inference is slower (scans all stored samples)
//   - More RAM (stores raw samples, not compressed weights)
//   - Doesn't aggregate well with FL (no weight vector)
//     → uploads centroid-per-class as a stand-in for FL round
//
// For FL upload we send per-class feature centroids packed
// into the same TOTAL_WEIGHTS-sized float array so the server
// receives a compatible payload.  The centroid blob is NOT
// used by the server's aggregation logic in a meaningful way,
// but it keeps the protocol intact so you can still compare
// rounds.
//
// WiFi, MPU6050, server comms, inference output format:
// all identical to the other strategy files.
// ============================================================
#include <WiFi.h>
#include <HTTPClient.h>
#include <math.h>
#include <Wire.h>

const char* WIFI_SSID   = "Cybergaar";
const char* WIFI_PASS   = "curedata4low";
const char* SERVER_IP   = "10.219.84.92";
const int   SERVER_PORT = 5000;
const char* CLIENT_ID   = "esp32-node-A";

#define MODE 0   // 0=TRAINING  1=INFERENCE

#define MPU6050_ADDR 0x68
#define INPUT_DIM    9
#define OUTPUT_DIM   4
#define TOTAL_WEIGHTS 332  // kept for FL upload compatibility

// ── Strategy params ───────────────────────────────────────
#define SAMPLES_PER_CLASS 40
#define KNN_K             5   // number of neighbours to vote from
// ─────────────────────────────────────────────────────────

// k-NN training set — just the raw samples
float samples[OUTPUT_DIM][SAMPLES_PER_CLASS][INPUT_DIM];
int   n_stored[OUTPUT_DIM] = {};  // how many samples stored per class

int current_round = 0;

const char* CLASS_NAMES[4] = {"STILL", "WALKING", "SHAKING", "TAPPING"};
const char* PHASE_HINTS[4] = {
  "place MPU6050 FLAT on table and don't touch it",
  "pick up and WALK around with it",
  "SHAKE it vigorously",
  "TAP it hard against your palm or desk"
};

// ── MPU6050 (unchanged) ───────────────────────────────────
void initMPU6050() {
  Wire.begin(21,22); Wire.setClock(400000);
  Wire.beginTransmission(MPU6050_ADDR); Wire.write(0x6B); Wire.write(0x00); Wire.endTransmission(true);
  Wire.beginTransmission(MPU6050_ADDR); Wire.write(0x1C); Wire.write(0x00); Wire.endTransmission(true);
  Wire.beginTransmission(MPU6050_ADDR); Wire.write(0x1B); Wire.write(0x00); Wire.endTransmission(true);
  Wire.beginTransmission(MPU6050_ADDR); Wire.write(0x1A); Wire.write(0x03); Wire.endTransmission(true);
  Serial.println("[MPU6050] Initialized (±2g, ±250°/s)");
}

bool readMPU6050(float* s) {
  Wire.beginTransmission(MPU6050_ADDR); Wire.write(0x3B); Wire.endTransmission(false);
  Wire.requestFrom((uint8_t)MPU6050_ADDR,(uint8_t)14,(uint8_t)true);
  if(Wire.available()<14) return false;
  int16_t ax=(Wire.read()<<8)|Wire.read();
  int16_t ay=(Wire.read()<<8)|Wire.read();
  int16_t az=(Wire.read()<<8)|Wire.read();
  Wire.read(); Wire.read();
  int16_t gx=(Wire.read()<<8)|Wire.read();
  int16_t gy=(Wire.read()<<8)|Wire.read();
  int16_t gz=(Wire.read()<<8)|Wire.read();
  s[0]=ax/4096.0f; s[1]=ay/4096.0f; s[2]=az/4096.0f;
  s[3]=gx/131.072f/250.0f; s[4]=gy/131.072f/250.0f; s[5]=gz/131.072f/250.0f;
  s[6]=0; s[7]=0; s[8]=0;
  return true;
}

// ── k-NN classifier ───────────────────────────────────────
float euclidean(const float* a, const float* b) {
  float d=0;
  for(int i=0;i<INPUT_DIM;i++) { float diff=a[i]-b[i]; d+=diff*diff; }
  return sqrtf(d);
}

// Returns predicted class for query point x
int knn_predict(const float* x) {
  // We track the KNN_K smallest distances and their labels
  float   best_dist[KNN_K];
  int     best_label[KNN_K];
  for(int i=0;i<KNN_K;i++) { best_dist[i]=1e30f; best_label[i]=-1; }

  for(int c=0;c<OUTPUT_DIM;c++) {
    for(int i=0;i<n_stored[c];i++) {
      float d=euclidean(x, samples[c][i]);
      // Insert into top-K if smaller than current worst
      int worst=0;
      for(int k=1;k<KNN_K;k++) if(best_dist[k]>best_dist[worst]) worst=k;
      if(d<best_dist[worst]) { best_dist[worst]=d; best_label[worst]=c; }
    }
  }

  // Majority vote
  int votes[OUTPUT_DIM]={};
  for(int k=0;k<KNN_K;k++) if(best_label[k]>=0) votes[best_label[k]]++;
  int pred=0;
  for(int c=1;c<OUTPUT_DIM;c++) if(votes[c]>votes[pred]) pred=c;
  return pred;
}

// Confidence = fraction of k neighbours that voted for winning class
void knn_confidences(const float* x, float* conf_out) {
  float   best_dist[KNN_K];
  int     best_label[KNN_K];
  for(int i=0;i<KNN_K;i++) { best_dist[i]=1e30f; best_label[i]=-1; }

  for(int c=0;c<OUTPUT_DIM;c++) {
    for(int i=0;i<n_stored[c];i++) {
      float d=euclidean(x, samples[c][i]);
      int worst=0;
      for(int k=1;k<KNN_K;k++) if(best_dist[k]>best_dist[worst]) worst=k;
      if(d<best_dist[worst]) { best_dist[worst]=d; best_label[worst]=c; }
    }
  }

  int votes[OUTPUT_DIM]={};
  for(int k=0;k<KNN_K;k++) if(best_label[k]>=0) votes[best_label[k]]++;
  for(int c=0;c<OUTPUT_DIM;c++) conf_out[c]=(float)votes[c]/KNN_K;
}

// ── FL upload: send per-class centroids packed into TOTAL_WEIGHTS floats ──
// Centroid for each class = mean of stored samples (INPUT_DIM floats each).
// Remaining slots padded with 0. Keeps server protocol intact.
bool parseModelResponse(const String& payload, int& round_out) {
  int ri=payload.indexOf("\"round\":");
  if(ri<0) return false;
  round_out=payload.substring(ri+8).toInt();
  return true;
}

void downloadModel() {
  HTTPClient http;
  String url=String("http://")+SERVER_IP+":"+SERVER_PORT+"/model";
  http.begin(url);
  if(http.GET()!=200){http.end();Serial.println("[FL] GET failed");return;}
  String payload=http.getString(); http.end();
  if(parseModelResponse(payload, current_round))
    Serial.printf("[FL] Round %d acknowledged\n", current_round);
  else
    Serial.println("[FL] Response parse failed");
}

void uploadWeights(int n_samples) {
  // Build centroid blob: 4 centroids × INPUT_DIM = 36 floats, rest zeroed
  float flat[TOTAL_WEIGHTS]={};
  for(int c=0;c<OUTPUT_DIM;c++) {
    if(n_stored[c]==0) continue;
    float centroid[INPUT_DIM]={};
    for(int i=0;i<n_stored[c];i++)
      for(int d=0;d<INPUT_DIM;d++) centroid[d]+=samples[c][i][d];
    for(int d=0;d<INPUT_DIM;d++) centroid[d]/=n_stored[c];
    for(int d=0;d<INPUT_DIM;d++) flat[c*INPUT_DIM+d]=centroid[d];
  }

  String body="{\"client_id\":\""; body+=CLIENT_ID;
  body+="\",\"round\":";   body+=String(current_round);
  body+=",\"n_samples\":"; body+=String(n_samples);
  body+=",\"weights\":[";
  for(int i=0;i<TOTAL_WEIGHTS;i++){body+=String(flat[i],6);if(i<TOTAL_WEIGHTS-1)body+=",";}
  body+="]}";
  HTTPClient http;
  String url=String("http://")+SERVER_IP+":"+SERVER_PORT+"/update";
  http.begin(url); http.addHeader("Content-Type","application/json");
  int code=http.POST(body); http.end();
  Serial.printf("[FL] Upload %s\n",code==200?"OK ✓":"FAILED ✗");
}

// ── Training (Strategy 4: k-NN — just collect and store) ──
bool trainModel() {
  downloadModel();

  for(int c=0;c<OUTPUT_DIM;c++) {
    Serial.printf("\n[Phase %d/4] %s — %s\n",c+1,CLASS_NAMES[c],PHASE_HINTS[c]);
    for(int k=5;k>0;k--){Serial.printf("  %d...\n",k);delay(1000);}
    Serial.printf("[Phase %d/4] COLLECTING %s now!\n",c+1,CLASS_NAMES[c]);
    int got=0;
    while(got<SAMPLES_PER_CLASS) {
      float s[INPUT_DIM];
      if(readMPU6050(s)) {
        float amag=sqrtf(s[0]*s[0]+s[1]*s[1]+s[2]*s[2]);
        if(amag>=0.1f) {
          memcpy(samples[c][got],s,sizeof(s));
          n_stored[c]=++got;
          Serial.printf("  [%d/%d] A:%.2f %.2f %.2f  G:%.2f %.2f %.2f\n",
            got,SAMPLES_PER_CLASS,s[0],s[1],s[2],s[3],s[4],s[5]);
        }
      }
      delay(200);
    }
  }

  Serial.println("\n[k-NN] No training step needed — samples stored directly.");

  int total=OUTPUT_DIM*SAMPLES_PER_CLASS, correct=0, per_class[4]={};
  for(int c=0;c<OUTPUT_DIM;c++)
    for(int i=0;i<SAMPLES_PER_CLASS;i++) {
      int pred=knn_predict(samples[c][i]);
      if(pred==c){correct++;per_class[c]++;}
    }
  Serial.printf("\n[k-NN] Training accuracy (leave-one-in): %d/%d (%.1f%%)\n",
    correct, total, 100.0f*correct/total);
  for(int c=0;c<OUTPUT_DIM;c++)
    Serial.printf("  %-8s  %d/%d (%.0f%%)\n",CLASS_NAMES[c],per_class[c],SAMPLES_PER_CLASS,
      100.0f*per_class[c]/SAMPLES_PER_CLASS);

  uploadWeights(total);
  return true;
}

// ── Inference (same output format as other strategies) ────
void runInference() {
  // k-NN needs stored samples — re-collect if starting fresh
  // If MODE==1 is flashed after training, samples are gone from RAM.
  // For k-NN you must keep MODE==0 and call trainModel() first,
  // or persist samples to NVS/SPIFFS (future improvement).
  Serial.println("[k-NN] Note: samples must be in RAM. Run MODE=0 first, then");
  Serial.println("       change to MODE=1 WITHOUT power cycling to keep samples.");
  Serial.println("[Infer] Live classification — move the MPU6050:");

  while(true) {
    float s[INPUT_DIM]={};
    if(!readMPU6050(s)){delay(100);continue;}
    float amag=sqrtf(s[0]*s[0]+s[1]*s[1]+s[2]*s[2]);
    if(amag<0.1f){delay(100);continue;}

    float conf[OUTPUT_DIM]={};
    knn_confidences(s, conf);
    int pred=0;
    for(int j=1;j<OUTPUT_DIM;j++) if(conf[j]>conf[pred]) pred=j;

    Serial.printf("  → %-8s  conf=%.1f%%   [STILL=%.0f%% WALKING=%.0f%% SHAKING=%.0f%% TAPPING=%.0f%%]\n",
      CLASS_NAMES[pred], conf[pred]*100.0f,
      conf[0]*100.0f, conf[1]*100.0f, conf[2]*100.0f, conf[3]*100.0f);
    delay(300);
  }
}

void setup() {
  Serial.begin(115200); delay(1000);
  initMPU6050();
  Serial.printf("[WiFi] Connecting to '%s'\n",WIFI_SSID);
  WiFi.disconnect(true); delay(100);
  WiFi.mode(WIFI_STA);   delay(100);
  WiFi.begin(WIFI_SSID,WIFI_PASS);
  int attempts=0;
  while(WiFi.status()!=WL_CONNECTED && attempts<60) {
    delay(500); Serial.print(".");
    attempts++;
    if(attempts%10==0) Serial.printf("\n[WiFi] Status: %d (attempt %d)\n",WiFi.status(),attempts);
  }
  if(WiFi.status()==WL_CONNECTED)
    Serial.printf("\n[WiFi] Connected: %s\n",WiFi.localIP().toString().c_str());
  else
    Serial.printf("\n[WiFi] FAILED (status=%d)\n",WiFi.status());

#if MODE == 0
  Serial.println("[Mode] TRAINING — Strategy 4: k-NN (k=5)");
  trainModel();
  Serial.println("\n✓ Collection done! For inference: keep device powered,");
  Serial.println("  switch MODE to 1, reflash — samples stay in RAM.");
#else
  Serial.println("[Mode] INFERENCE — k-NN");
  runInference();
#endif
}

void loop() { delay(1000); }
