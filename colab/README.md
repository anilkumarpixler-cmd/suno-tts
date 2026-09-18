# Colab Chatterbox worker

Local `suno-tts` stores family recordings and proxies convert. This process only runs Chatterbox on a Colab T4.

Uses **localtunnel** (`https://xxxx.loca.lt`). Do not use ngrok.

1. Runtime → T4 GPU. Upload `gpu_app.py`.
2. Run `Suno_Chatterbox.ipynb`.
3. Put the printed URL in **suno-tts/.env** (not Expo) and restart uvicorn:

```text
GPU_URL=https://xxxx.loca.lt
```

Expo only needs:

```text
EXPO_PUBLIC_API_URL=http://YOUR_PC_LAN_IP:8002
```

4. `GET https://xxxx.loca.lt/health` should return `"device": "cuda"`.

`POST /v1/convert` on Colab is multipart `text`, `language`, `audio`. The phone calls `POST http://PC:8002/v1/convert` with `voice_id` instead.
