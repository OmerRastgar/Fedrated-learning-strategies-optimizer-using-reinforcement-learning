// ============================================================
// main_adam.cpp  —  STRATEGY 3: Adam Optimizer
//
// Differences vs main_sgd.cpp:
//   - Adam optimizer (adaptive per-weight learning rates)
//     β1=0.9, β2=0.999, ε=1e-8, LR=0.001
//   - Shuffled sample order each epoch (Fisher-Yates)
//   - More epochs (25), same 40 samples/class
//   - Per-epoch accuracy logged
//
// Adam typically converges faster and more reliably than SGD
// or momentum SGD, especially with small datasets.
//
// Everything else (WiFi, MPU6050, server comms, inference)
// is identical across all strategy files.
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
#define INPUT_DIM     9
#define HIDDEN1      16
#define HIDDEN2       8
#define OUTPUT_DIM    4
#define TOTAL_WEIGHTS 332

// ── Strategy params ───────────────────────────────────────
#define SAMPLES_PER_CLASS 40
#define LOCAL_EPOCHS      25
#define ADAM_LR           0.001f
#define ADAM_B1           0.9f
#define ADAM_B2           0.999f
#define ADAM_EPS          1e-8f
// ─────────────────────────────────────────────────────────

float W1[INPUT_DIM][HIDDEN1], b1[HIDDEN1];
float W2[HIDDEN1][HIDDEN2],   b2[HIDDEN2];
float W3[HIDDEN2][OUTPUT_DIM],b3[OUTPUT_DIM];
int current_round = 0;

float samples[4][SAMPLES_PER_CLASS][INPUT_DIM];

// ── Adam moment buffers (m=1st, v=2nd) ───────────────────
float mW1[INPUT_DIM][HIDDEN1]={}, mb1[HIDDEN1]={};
float mW2[HIDDEN1][HIDDEN2]={},   mb2[HIDDEN2]={};
float mW3[HIDDEN2][OUTPUT_DIM]={},mb3[OUTPUT_DIM]={};
float vW1[INPUT_DIM][HIDDEN1]={}, vb1[HIDDEN1]={};
float vW2[HIDDEN1][HIDDEN2]={},   vb2[HIDDEN2]={};
float vW3[HIDDEN2][OUTPUT_DIM]={},vb3[OUTPUT_DIM]={};
int adam_t = 0;  // global step counter for bias correction

const char* CLASS_NAMES[4] = {"STILL", "WALKING", "SHAKING", "TAPPING"};
const char* PHASE_HINTS[4] = {
  "place MPU6050 FLAT on table and don't touch it",
  "pick up and WALK around with it",
  "SHAKE it vigorously",
  "TAP it hard against your palm or desk"
};

// ── Weights helpers ───────────────────────────────────────
void flattenWeights(float* flat) {
  int idx=0;
  for(int i=0;i<INPUT_DIM;i++)  for(int j=0;j<HIDDEN1;j++)    flat[idx++]=W1[i][j];
  for(int j=0;j<HIDDEN1;j++)    flat[idx++]=b1[j];
  for(int i=0;i<HIDDEN1;i++)    for(int j=0;j<HIDDEN2;j++)    flat[idx++]=W2[i][j];
  for(int j=0;j<HIDDEN2;j++)    flat[idx++]=b2[j];
  for(int i=0;i<HIDDEN2;i++)    for(int j=0;j<OUTPUT_DIM;j++) flat[idx++]=W3[i][j];
  for(int j=0;j<OUTPUT_DIM;j++) flat[idx++]=b3[j];
}

void unflattenWeights(float* flat) {
  int idx=0;
  for(int i=0;i<INPUT_DIM;i++)  for(int j=0;j<HIDDEN1;j++)    W1[i][j]=flat[idx++];
  for(int j=0;j<HIDDEN1;j++)    b1[j]=flat[idx++];
  for(int i=0;i<HIDDEN1;i++)    for(int j=0;j<HIDDEN2;j++)    W2[i][j]=flat[idx++];
  for(int j=0;j<HIDDEN2;j++)    b2[j]=flat[idx++];
  for(int i=0;i<HIDDEN2;i++)    for(int j=0;j<OUTPUT_DIM;j++) W3[i][j]=flat[idx++];
  for(int j=0;j<OUTPUT_DIM;j++) b3[j]=flat[idx++];
}

bool parseModelResponse(const String& payload, int& round_out, float* weights_out) {
  int ri=payload.indexOf("\"round\":");
  if(ri<0) return false;
  round_out=payload.substring(ri+8).toInt();
  int start=payload.indexOf("\"weights\":[");
  if(start<0) return false;
  start=payload.indexOf('[',start)+1;
  int end=payload.indexOf(']',start);
  if(end<0) return false;
  String arr=payload.substring(start,end);
  int idx=0,pos=0;
  while(idx<TOTAL_WEIGHTS && pos<(int)arr.length()) {
    int comma=arr.indexOf(',',pos);
    String token=(comma<0)?arr.substring(pos):arr.substring(pos,comma);
    token.trim(); weights_out[idx++]=token.toFloat();
    if(comma<0) break; pos=comma+1;
  }
  return (idx==TOTAL_WEIGHTS);
}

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

// ── Network ───────────────────────────────────────────────
void initWeightsLocal() {
  auto xav=[](int fan_in,int fan_out)->float {
    float limit=sqrtf(6.0f/(fan_in+fan_out));
    return ((float)((int32_t)esp_random()%2001-1000)/1000.0f)*limit;
  };
  for(int i=0;i<INPUT_DIM;i++) for(int j=0;j<HIDDEN1;j++) W1[i][j]=xav(INPUT_DIM,HIDDEN1);
  for(int j=0;j<HIDDEN1;j++) b1[j]=0;
  for(int i=0;i<HIDDEN1;i++) for(int j=0;j<HIDDEN2;j++) W2[i][j]=xav(HIDDEN1,HIDDEN2);
  for(int j=0;j<HIDDEN2;j++) b2[j]=0;
  for(int i=0;i<HIDDEN2;i++) for(int j=0;j<OUTPUT_DIM;j++) W3[i][j]=xav(HIDDEN2,OUTPUT_DIM);
  for(int j=0;j<OUTPUT_DIM;j++) b3[j]=0;
  // reset Adam moments and step counter
  memset(mW1,0,sizeof(mW1)); memset(mb1,0,sizeof(mb1));
  memset(mW2,0,sizeof(mW2)); memset(mb2,0,sizeof(mb2));
  memset(mW3,0,sizeof(mW3)); memset(mb3,0,sizeof(mb3));
  memset(vW1,0,sizeof(vW1)); memset(vb1,0,sizeof(vb1));
  memset(vW2,0,sizeof(vW2)); memset(vb2,0,sizeof(vb2));
  memset(vW3,0,sizeof(vW3)); memset(vb3,0,sizeof(vb3));
  adam_t = 0;
  Serial.println("[FL] Weights initialized locally (Xavier)");
}

inline float relu(float x) { return x>0?x:0; }

void forward(const float* x, float* h1, float* h2, float* out) {
  for(int j=0;j<HIDDEN1;j++) {
    float s=b1[j]; for(int i=0;i<INPUT_DIM;i++) s+=x[i]*W1[i][j]; h1[j]=relu(s);
  }
  for(int j=0;j<HIDDEN2;j++) {
    float s=b2[j]; for(int i=0;i<HIDDEN1;i++) s+=h1[i]*W2[i][j]; h2[j]=relu(s);
  }
  float sum_exp=0;
  for(int j=0;j<OUTPUT_DIM;j++) {
    float s=b3[j]; for(int i=0;i<HIDDEN2;i++) s+=h2[i]*W3[i][j]; out[j]=expf(s); sum_exp+=out[j];
  }
  for(int j=0;j<OUTPUT_DIM;j++) out[j]/=sum_exp;
}

int infer(const float* x) {
  float h1[HIDDEN1],h2[HIDDEN2],out[OUTPUT_DIM];
  forward(x,h1,h2,out);
  int best=0;
  for(int j=1;j<OUTPUT_DIM;j++) if(out[j]>out[best]) best=j;
  return best;
}

// Inline Adam update for a single weight given its gradient
// m, v are the moment accumulators; t is the global step
inline void adam_update(float& w, float& m, float& v, float grad, int t) {
  m = ADAM_B1*m + (1.0f-ADAM_B1)*grad;
  v = ADAM_B2*v + (1.0f-ADAM_B2)*grad*grad;
  float m_hat = m / (1.0f - powf(ADAM_B1, t));
  float v_hat = v / (1.0f - powf(ADAM_B2, t));
  w -= ADAM_LR * m_hat / (sqrtf(v_hat) + ADAM_EPS);
}

void adam_step(const float* x, const float* target) {
  adam_t++;  // increment global step before bias correction
  float h1[HIDDEN1],h2[HIDDEN2],out[OUTPUT_DIM];
  forward(x,h1,h2,out);

  float dout[OUTPUT_DIM];
  for(int j=0;j<OUTPUT_DIM;j++) dout[j]=out[j]-target[j];

  float dh2[HIDDEN2]={};
  for(int i=0;i<HIDDEN2;i++) {
    for(int j=0;j<OUTPUT_DIM;j++) {
      adam_update(W3[i][j], mW3[i][j], vW3[i][j], dout[j]*h2[i], adam_t);
      dh2[i]+=dout[j]*W3[i][j];
    }
  }
  for(int j=0;j<OUTPUT_DIM;j++) adam_update(b3[j], mb3[j], vb3[j], dout[j], adam_t);
  for(int i=0;i<HIDDEN2;i++) dh2[i]=(h2[i]>0)?dh2[i]:0;

  float dh1[HIDDEN1]={};
  for(int i=0;i<HIDDEN1;i++) {
    for(int j=0;j<HIDDEN2;j++) {
      adam_update(W2[i][j], mW2[i][j], vW2[i][j], dh2[j]*h1[i], adam_t);
      dh1[i]+=dh2[j]*W2[i][j];
    }
  }
  for(int j=0;j<HIDDEN2;j++) adam_update(b2[j], mb2[j], vb2[j], dh2[j], adam_t);
  for(int i=0;i<HIDDEN1;i++) dh1[i]=(h1[i]>0)?dh1[i]:0;

  for(int i=0;i<INPUT_DIM;i++) for(int j=0;j<HIDDEN1;j++)
    adam_update(W1[i][j], mW1[i][j], vW1[i][j], dh1[j]*x[i], adam_t);
  for(int j=0;j<HIDDEN1;j++) adam_update(b1[j], mb1[j], vb1[j], dh1[j], adam_t);
}

void shuffleIndices(int* idx, int n) {
  for(int i=n-1;i>0;i--) {
    int j=esp_random()%(i+1);
    int tmp=idx[i]; idx[i]=idx[j]; idx[j]=tmp;
  }
}

// ── Server comms (unchanged) ──────────────────────────────
void downloadModel() {
  HTTPClient http;
  String url=String("http://")+SERVER_IP+":"+SERVER_PORT+"/model";
  http.begin(url);
  if(http.GET()!=200){http.end();Serial.println("[FL] GET failed");return;}
  String payload=http.getString(); http.end();
  float flat[TOTAL_WEIGHTS];
  if(parseModelResponse(payload,current_round,flat)) {
    unflattenWeights(flat);
    Serial.printf("[FL] Model downloaded (round %d)\n",current_round);
  } else Serial.println("[FL] Model parse failed");
}

void uploadWeights(int n_samples) {
  float flat[TOTAL_WEIGHTS]; flattenWeights(flat);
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

// ── Training (Strategy 3: Adam + shuffle) ─────────────────
bool trainModel() {
  downloadModel();

  for(int c=0;c<4;c++) {
    Serial.printf("\n[Phase %d/4] %s — %s\n",c+1,CLASS_NAMES[c],PHASE_HINTS[c]);
    for(int k=5;k>0;k--){Serial.printf("  %d...\n",k);delay(1000);}
    Serial.printf("[Phase %d/4] COLLECTING %s now!\n",c+1,CLASS_NAMES[c]);
    int got=0;
    while(got<SAMPLES_PER_CLASS) {
      float s[INPUT_DIM];
      if(readMPU6050(s)) {
        float amag=sqrtf(s[0]*s[0]+s[1]*s[1]+s[2]*s[2]);
        if(amag>=0.1f) {
          memcpy(samples[c][got],s,sizeof(s)); got++;
          Serial.printf("  [%d/%d] A:%.2f %.2f %.2f  G:%.2f %.2f %.2f\n",
            got,SAMPLES_PER_CLASS,s[0],s[1],s[2],s[3],s[4],s[5]);
        }
      }
      delay(200);
    }
  }

  const int TOTAL_SAMPLES = 4*SAMPLES_PER_CLASS;
  int order[TOTAL_SAMPLES];
  for(int i=0;i<TOTAL_SAMPLES;i++) order[i]=i;

  Serial.println("\n[Adam] Training: Adam optimizer + shuffled epochs...");
  for(int epoch=0;epoch<LOCAL_EPOCHS;epoch++) {
    shuffleIndices(order, TOTAL_SAMPLES);
    float loss=0;
    for(int t=0;t<TOTAL_SAMPLES;t++) {
      int c=order[t]/SAMPLES_PER_CLASS;
      int i=order[t]%SAMPLES_PER_CLASS;
      float target[OUTPUT_DIM]={}; target[c]=1.0f;
      adam_step(samples[c][i], target);
      float h1[HIDDEN1],h2[HIDDEN2],out[OUTPUT_DIM];
      forward(samples[c][i],h1,h2,out);
      loss-=logf(out[c]+1e-7f);
    }
    int correct=0;
    for(int c=0;c<4;c++)
      for(int i=0;i<SAMPLES_PER_CLASS;i++)
        if(infer(samples[c][i])==c) correct++;
    Serial.printf("  Epoch %2d  loss=%.4f  acc=%.1f%%\n",
      epoch+1, loss/TOTAL_SAMPLES, 100.0f*correct/TOTAL_SAMPLES);
  }

  uploadWeights(TOTAL_SAMPLES);

  int total=TOTAL_SAMPLES, correct=0, per_class[4]={};
  for(int c=0;c<4;c++)
    for(int i=0;i<SAMPLES_PER_CLASS;i++) {
      int pred=infer(samples[c][i]);
      if(pred==c){correct++;per_class[c]++;}
    }
  Serial.printf("\n[Adam] Training accuracy: %d/%d (%.1f%%)\n",correct,total,100.0f*correct/total);
  for(int c=0;c<4;c++)
    Serial.printf("  %-8s  %d/%d (%.0f%%)\n",CLASS_NAMES[c],per_class[c],SAMPLES_PER_CLASS,
      100.0f*per_class[c]/SAMPLES_PER_CLASS);
  return true;
}

// ── Inference (unchanged) ─────────────────────────────────
void runInference() {
  downloadModel();
  Serial.println("[Infer] Live classification — move the MPU6050:");
  while(true) {
    float s[INPUT_DIM]={};
    if(!readMPU6050(s)){delay(100);continue;}
    float amag=sqrtf(s[0]*s[0]+s[1]*s[1]+s[2]*s[2]);
    if(amag<0.1f){delay(100);continue;}
    float h1[HIDDEN1],h2[HIDDEN2],out[OUTPUT_DIM];
    forward(s,h1,h2,out);
    int pred=0;
    for(int j=1;j<OUTPUT_DIM;j++) if(out[j]>out[pred]) pred=j;
    Serial.printf("  → %-8s  conf=%.1f%%   [STILL=%.0f%% WALKING=%.0f%% SHAKING=%.0f%% TAPPING=%.0f%%]\n",
      CLASS_NAMES[pred],out[pred]*100.0f,
      out[0]*100.0f,out[1]*100.0f,out[2]*100.0f,out[3]*100.0f);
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
  initWeightsLocal();
#if MODE == 0
  Serial.println("[Mode] TRAINING — Strategy 3: Adam optimizer");
  trainModel();
  Serial.println("\n✓ Done! Switch MODE to 1 and reflash for inference.");
#else
  Serial.println("[Mode] INFERENCE");
  runInference();
#endif
}

void loop() { delay(1000); }
