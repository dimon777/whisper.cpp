// Real-time speech recognition over WebSocket
//
// Wraps the core stream.cpp logic into a WebSocket server.
// Audio is received via WebSocket (PCM 16-bit 16kHz mono) on /realtime,
// inference runs in the main loop, and transcribed text is broadcast
// back to all connected WebSocket clients.
//
// Usage:
//   ./stream_websocket -m models/ggml-base.en.bin --port 8080 -t 4 --step 500
//
#include "common-whisper.h"
#include "common.h"
#include "crow.h"
#include "whisper.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <deque>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// ---------------------------------------------------------------------------
// Thread-safe audio ring buffer (replaces SDL audio capture from stream.cpp)
// ---------------------------------------------------------------------------
class AudioBuffer {
public:
  explicit AudioBuffer(int32_t len_ms)
      : m_len_ms(len_ms), m_max_samples(static_cast<size_t>(
                              (len_ms * WHISPER_SAMPLE_RATE) / 1000)) {}

  // Compatibility stubs matching the audio_async interface
  bool init(int32_t /*capture_id*/, int32_t sample_rate) {
    m_sample_rate = sample_rate;
    m_max_samples = static_cast<size_t>((m_len_ms * m_sample_rate) / 1000);
    return true;
  }
  bool resume() { return true; }
  bool pause() { return true; }

  void clear() {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_buffer.clear();
  }

  // Get up to `ms` milliseconds of audio from the END of the buffer.
  void get(int32_t ms, std::vector<float> &result) {
    std::lock_guard<std::mutex> lock(m_mutex);

    const size_t n_samples_req =
        static_cast<size_t>((ms * m_sample_rate) / 1000);
    const size_t n_available = m_buffer.size();
    const size_t n_take = std::min(n_samples_req, n_available);

    result.resize(n_take);
    for (size_t i = 0; i < n_take; ++i) {
      result[i] = m_buffer[n_available - n_take + i];
    }
  }

  // Append incoming raw PCM-16 LE audio bytes.
  void add_pcm16(const uint8_t *data, size_t size) {
    std::lock_guard<std::mutex> lock(m_mutex);
    const size_t n_samples = size / 2;
    const int16_t *pcm16 = reinterpret_cast<const int16_t *>(data);

    for (size_t i = 0; i < n_samples; ++i) {
      m_buffer.push_back(static_cast<float>(pcm16[i]) / 32768.0f);
    }

    // Maintain a sliding window – drop oldest samples when exceeding max.
    while (m_buffer.size() > m_max_samples) {
      m_buffer.pop_front();
    }
  }

private:
  std::deque<float> m_buffer;
  std::mutex m_mutex;
  int32_t m_len_ms;
  int32_t m_sample_rate = WHISPER_SAMPLE_RATE; // 16 000
  size_t m_max_samples = 0;
};

// ---------------------------------------------------------------------------
// Global running flag (for clean shutdown via Ctrl-C)
// ---------------------------------------------------------------------------
static std::atomic<bool> g_running(true);
static crow::SimpleApp *g_app = nullptr; // for signal handler access

static void signal_handler(int /*sig*/) {
  g_running = false;
  if (g_app) {
    g_app->stop();
  }
}

// ---------------------------------------------------------------------------
// Command-line parameters – mirrors stream.cpp and adds --port
// ---------------------------------------------------------------------------
struct whisper_params {
  int32_t n_threads = std::min(4, (int32_t)std::thread::hardware_concurrency());
  int32_t step_ms = 3000;
  int32_t length_ms = 10000;
  int32_t keep_ms = 200;
  int32_t capture_id = -1;
  int32_t max_tokens = 32;
  int32_t audio_ctx = 0;
  int32_t beam_size = -1;

  float vad_thold = 0.6f;
  float freq_thold = 100.0f;

  bool translate = false;
  bool no_fallback = false;
  bool print_special = false;
  bool no_context = true;
  bool no_timestamps = false;
  bool tinydiarize = false;
  bool save_audio = false;
  bool use_gpu = true;
  bool flash_attn = true;

  // WebSocket server
  int32_t port = 8080;

  std::string language = "en";
  std::string model = "models/ggml-base.en.bin";
  std::string fname_out;
};

static void whisper_print_usage(int /*argc*/, char **argv,
                                const whisper_params &params);

static bool whisper_params_parse(int argc, char **argv,
                                 whisper_params &params) {
  for (int i = 1; i < argc; i++) {
    std::string arg = argv[i];

    if (arg == "-h" || arg == "--help") {
      whisper_print_usage(argc, argv, params);
      exit(0);
    } else if (arg == "-t" || arg == "--threads") {
      params.n_threads = std::stoi(argv[++i]);
    } else if (arg == "--step") {
      params.step_ms = std::stoi(argv[++i]);
    } else if (arg == "--length") {
      params.length_ms = std::stoi(argv[++i]);
    } else if (arg == "--keep") {
      params.keep_ms = std::stoi(argv[++i]);
    } else if (arg == "-c" || arg == "--capture") {
      params.capture_id = std::stoi(argv[++i]);
    } else if (arg == "-mt" || arg == "--max-tokens") {
      params.max_tokens = std::stoi(argv[++i]);
    } else if (arg == "-ac" || arg == "--audio-ctx") {
      params.audio_ctx = std::stoi(argv[++i]);
    } else if (arg == "-bs" || arg == "--beam-size") {
      params.beam_size = std::stoi(argv[++i]);
    } else if (arg == "-vth" || arg == "--vad-thold") {
      params.vad_thold = std::stof(argv[++i]);
    } else if (arg == "-fth" || arg == "--freq-thold") {
      params.freq_thold = std::stof(argv[++i]);
    } else if (arg == "-tr" || arg == "--translate") {
      params.translate = true;
    } else if (arg == "-nf" || arg == "--no-fallback") {
      params.no_fallback = true;
    } else if (arg == "-ps" || arg == "--print-special") {
      params.print_special = true;
    } else if (arg == "-kc" || arg == "--keep-context") {
      params.no_context = false;
    } else if (arg == "-l" || arg == "--language") {
      params.language = argv[++i];
    } else if (arg == "-m" || arg == "--model") {
      params.model = argv[++i];
    } else if (arg == "-f" || arg == "--file") {
      params.fname_out = argv[++i];
    } else if (arg == "-tdrz" || arg == "--tinydiarize") {
      params.tinydiarize = true;
    } else if (arg == "-sa" || arg == "--save-audio") {
      params.save_audio = true;
    } else if (arg == "-ng" || arg == "--no-gpu") {
      params.use_gpu = false;
    } else if (arg == "-fa" || arg == "--flash-attn") {
      params.flash_attn = true;
    } else if (arg == "-nfa" || arg == "--no-flash-attn") {
      params.flash_attn = false;
    } else if (arg == "--port") {
      params.port = std::stoi(argv[++i]);
    } else {
      fprintf(stderr, "error: unknown argument: %s\n", arg.c_str());
      whisper_print_usage(argc, argv, params);
      exit(1);
    }
  }
  return true;
}

static void whisper_print_usage(int /*argc*/, char **argv,
                                const whisper_params &params) {
  fprintf(stderr, "\n");
  fprintf(stderr, "usage: %s [options]\n", argv[0]);
  fprintf(stderr, "\n");
  fprintf(stderr, "options:\n");
  fprintf(stderr, "  -h,       --help          [default] show this help "
                  "message and exit\n");
  fprintf(stderr,
          "  -t N,     --threads N     [%-7d] number of threads to use during "
          "computation\n",
          params.n_threads);
  fprintf(
      stderr,
      "            --step N        [%-7d] audio step size in milliseconds\n",
      params.step_ms);
  fprintf(stderr,
          "            --length N      [%-7d] audio length in milliseconds\n",
          params.length_ms);
  fprintf(stderr,
          "            --keep N        [%-7d] audio to keep from previous step "
          "in ms\n",
          params.keep_ms);
  fprintf(stderr,
          "  -c ID,    --capture ID    [%-7d] capture device ID (unused, for "
          "compat)\n",
          params.capture_id);
  fprintf(stderr,
          "  -mt N,    --max-tokens N  [%-7d] maximum number of tokens per "
          "audio chunk\n",
          params.max_tokens);
  fprintf(stderr,
          "  -ac N,    --audio-ctx N   [%-7d] audio context size (0 - all)\n",
          params.audio_ctx);
  fprintf(stderr,
          "  -bs N,    --beam-size N   [%-7d] beam size for beam search\n",
          params.beam_size);
  fprintf(stderr,
          "  -vth N,   --vad-thold N   [%-7.2f] voice activity detection "
          "threshold\n",
          params.vad_thold);
  fprintf(stderr,
          "  -fth N,   --freq-thold N  [%-7.2f] high-pass frequency cutoff\n",
          params.freq_thold);
  fprintf(stderr,
          "  -tr,      --translate     [%-7s] translate from source language "
          "to english\n",
          params.translate ? "true" : "false");
  fprintf(stderr,
          "  -nf,      --no-fallback   [%-7s] do not use temperature fallback "
          "while decoding\n",
          params.no_fallback ? "true" : "false");
  fprintf(stderr, "  -ps,      --print-special [%-7s] print special tokens\n",
          params.print_special ? "true" : "false");
  fprintf(
      stderr,
      "  -kc,      --keep-context  [%-7s] keep context between audio chunks\n",
      params.no_context ? "false" : "true");
  fprintf(stderr, "  -l LANG,  --language LANG [%-7s] spoken language\n",
          params.language.c_str());
  fprintf(stderr, "  -m FNAME, --model FNAME   [%-7s] model path\n",
          params.model.c_str());
  fprintf(stderr, "  -f FNAME, --file FNAME    [%-7s] text output file name\n",
          params.fname_out.c_str());
  fprintf(stderr,
          "  -tdrz,    --tinydiarize   [%-7s] enable tinydiarize (requires a "
          "tdrz model)\n",
          params.tinydiarize ? "true" : "false");
  fprintf(
      stderr,
      "  -sa,      --save-audio    [%-7s] save the recorded audio to a file\n",
      params.save_audio ? "true" : "false");
  fprintf(stderr, "  -ng,      --no-gpu        [%-7s] disable GPU inference\n",
          params.use_gpu ? "false" : "true");
  fprintf(stderr,
          "  -fa,      --flash-attn    [%-7s] enable flash attention during "
          "inference\n",
          params.flash_attn ? "true" : "false");
  fprintf(stderr,
          "  -nfa,     --no-flash-attn [%-7s] disable flash attention during "
          "inference\n",
          params.flash_attn ? "false" : "true");
  fprintf(stderr, "            --port N        [%-7d] WebSocket server port\n",
          params.port);
  fprintf(stderr, "\n");
}

// ---------------------------------------------------------------------------
// main — the core transcription loop is intentionally kept identical to
// stream.cpp; only the audio source (WebSocket vs SDL) and the result
// delivery (WebSocket broadcast vs terminal) are changed.
// ---------------------------------------------------------------------------
int main(int argc, char **argv) {
  ggml_backend_load_all();

  whisper_params params;
  if (!whisper_params_parse(argc, argv, params)) {
    return 1;
  }

  // Register signal handlers for clean shutdown
  signal(SIGINT, signal_handler);
  signal(SIGTERM, signal_handler);

  // ---- parameter adjustments (same as stream.cpp) -----------------------
  params.keep_ms = std::min(params.keep_ms, params.step_ms);
  params.length_ms = std::max(params.length_ms, params.step_ms);

  const int n_samples_step =
      static_cast<int>((1e-3 * params.step_ms) * WHISPER_SAMPLE_RATE);
  const int n_samples_len =
      static_cast<int>((1e-3 * params.length_ms) * WHISPER_SAMPLE_RATE);
  const int n_samples_keep =
      static_cast<int>((1e-3 * params.keep_ms) * WHISPER_SAMPLE_RATE);
  const int n_samples_30s =
      static_cast<int>((1e-3 * 30000.0) * WHISPER_SAMPLE_RATE);

  const bool use_vad = n_samples_step <= 0;

  const int n_new_line =
      !use_vad ? std::max(1, params.length_ms / params.step_ms - 1) : 1;

  params.no_timestamps = !use_vad;
  params.no_context |= use_vad;
  params.max_tokens = 0;

  // ---- audio buffer (replaces SDL audio_async) --------------------------
  AudioBuffer audio(params.length_ms);
  if (!audio.init(params.capture_id, WHISPER_SAMPLE_RATE)) {
    fprintf(stderr, "%s: audio.init() failed!\n", __func__);
    return 1;
  }
  audio.resume();

  // ---- whisper model init -----------------------------------------------
  if (params.language != "auto" &&
      whisper_lang_id(params.language.c_str()) == -1) {
    fprintf(stderr, "error: unknown language '%s'\n", params.language.c_str());
    whisper_print_usage(argc, argv, params);
    exit(0);
  }

  struct whisper_context_params cparams = whisper_context_default_params();
  cparams.use_gpu = params.use_gpu;
  cparams.flash_attn = params.flash_attn;

  struct whisper_context *ctx =
      whisper_init_from_file_with_params(params.model.c_str(), cparams);
  if (ctx == nullptr) {
    fprintf(stderr, "error: failed to initialize whisper context\n");
    return 2;
  }

  // ---- Crow WebSocket server on /realtime -------------------------------
  crow::SimpleApp app;
  g_app = &app; // allow signal handler to stop the server
  std::mutex conn_mutex;
  std::vector<crow::websocket::connection *> connections;

  CROW_ROUTE(app, "/realtime")
      .websocket(&app)
      .onopen([&](crow::websocket::connection &conn) {
        std::lock_guard<std::mutex> lock(conn_mutex);
        connections.push_back(&conn);
        fprintf(stderr, "[ws] client connected  (total: %zu)\n",
                connections.size());
      })
      .onclose(
          [&](crow::websocket::connection &conn, const std::string &reason) {
            std::lock_guard<std::mutex> lock(conn_mutex);
            connections.erase(
                std::remove(connections.begin(), connections.end(), &conn),
                connections.end());
            fprintf(stderr, "[ws] client disconnected: %s  (total: %zu)\n",
                    reason.c_str(), connections.size());
          })
      .onmessage([&](crow::websocket::connection & /*conn*/,
                     const std::string &data, bool is_binary) {
        if (is_binary) {
          if (data.size() % 2 != 0) {
            fprintf(stderr, "[ws] warning: odd byte count %zu\n", data.size());
          }
          audio.add_pcm16(reinterpret_cast<const uint8_t *>(data.data()),
                          data.size());
        } else {
          // Text messages could be used for control in the future.
          fprintf(stderr, "[ws] text msg (%zu bytes): %.50s\n", data.size(),
                  data.c_str());
        }
      });

  // Prevent Crow from installing its own SIGINT/SIGTERM handlers
  // so our signal_handler (which sets g_running=false AND calls app.stop())
  // remains in control.
  app.signal_clear();

  // Re-register our handlers AFTER signal_clear
  signal(SIGINT, signal_handler);
  signal(SIGTERM, signal_handler);

  // Launch server in a background thread
  std::thread server_thread(
      [&]() { app.port(params.port).multithreaded().run(); });

  // ---- buffers for the inference loop -----------------------------------
  std::vector<float> pcmf32(n_samples_30s, 0.0f);
  std::vector<float> pcmf32_old;
  std::vector<float> pcmf32_new(n_samples_30s, 0.0f);

  std::vector<whisper_token> prompt_tokens;

  // ---- status banner (same as stream.cpp) -------------------------------
  {
    fprintf(stderr, "\n");
    if (!whisper_is_multilingual(ctx)) {
      if (params.language != "en" || params.translate) {
        params.language = "en";
        params.translate = false;
        fprintf(stderr,
                "%s: WARNING: model is not multilingual, "
                "ignoring language and translation options\n",
                __func__);
      }
    }
    fprintf(
        stderr,
        "%s: processing %d samples (step = %.1f sec / len = %.1f sec / "
        "keep = %.1f sec), %d threads, lang = %s, task = %s, "
        "timestamps = %d ...\n",
        __func__, n_samples_step, float(n_samples_step) / WHISPER_SAMPLE_RATE,
        float(n_samples_len) / WHISPER_SAMPLE_RATE,
        float(n_samples_keep) / WHISPER_SAMPLE_RATE, params.n_threads,
        params.language.c_str(), params.translate ? "translate" : "transcribe",
        params.no_timestamps ? 0 : 1);

    if (!use_vad) {
      fprintf(stderr, "%s: n_new_line = %d, no_context = %d\n", __func__,
              n_new_line, params.no_context);
    } else {
      fprintf(stderr, "%s: using VAD, will transcribe on speech activity\n",
              __func__);
    }
    fprintf(stderr, "\n");
  }

  // ---- optional output file & wav writer --------------------------------
  int n_iter = 0;

  std::ofstream fout;
  if (!params.fname_out.empty()) {
    fout.open(params.fname_out);
    if (!fout.is_open()) {
      fprintf(stderr, "%s: failed to open output file '%s'!\n", __func__,
              params.fname_out.c_str());
      return 1;
    }
  }

  wav_writer wavWriter;
  if (params.save_audio) {
    time_t now = time(0);
    char buffer[80];
    strftime(buffer, sizeof(buffer), "%Y%m%d%H%M%S", localtime(&now));
    std::string filename = std::string(buffer) + ".wav";
    wavWriter.open(filename, WHISPER_SAMPLE_RATE, 16, 1);
  }

  printf("[WebSocket server listening on port %d — endpoint /realtime]\n",
         params.port);
  fflush(stdout);

  auto t_last = std::chrono::high_resolution_clock::now();
  const auto t_start = t_last;

  // =======================================================================
  // Main audio processing loop  (logic kept identical to stream.cpp)
  // =======================================================================
  while (g_running) {
    if (params.save_audio) {
      wavWriter.write(pcmf32_new.data(), pcmf32_new.size());
    }

    // ---- collect audio ------------------------------------------------
    if (!use_vad) {
      // Sliding-window mode
      while (true) {
        audio.get(params.step_ms, pcmf32_new);

        if ((int)pcmf32_new.size() > 2 * n_samples_step) {
          fprintf(stderr,
                  "\n\n%s: WARNING: cannot process audio fast enough, "
                  "dropping audio ...\n\n",
                  __func__);
          audio.clear();
          continue;
        }
        if ((int)pcmf32_new.size() >= n_samples_step) {
          audio.clear();
          break;
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (!g_running)
          break;
      }
      if (!g_running)
        break;

      const int n_samples_new = pcmf32_new.size();
      const int n_samples_take =
          std::min((int)pcmf32_old.size(),
                   std::max(0, n_samples_keep + n_samples_len - n_samples_new));

      pcmf32.resize(n_samples_new + n_samples_take);

      for (int i = 0; i < n_samples_take; i++) {
        pcmf32[i] = pcmf32_old[pcmf32_old.size() - n_samples_take + i];
      }
      memcpy(pcmf32.data() + n_samples_take, pcmf32_new.data(),
             n_samples_new * sizeof(float));

      pcmf32_old = pcmf32;

    } else {
      // VAD mode
      const auto t_now = std::chrono::high_resolution_clock::now();
      const auto t_diff =
          std::chrono::duration_cast<std::chrono::milliseconds>(t_now - t_last)
              .count();

      if (t_diff < 2000) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        continue;
      }

      audio.get(2000, pcmf32_new);

      if (::vad_simple(pcmf32_new, WHISPER_SAMPLE_RATE, 1000, params.vad_thold,
                       params.freq_thold, false)) {
        audio.get(params.length_ms, pcmf32);
      } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        continue;
      }
      t_last = t_now;
    }

    // ---- run whisper inference ----------------------------------------
    {
      whisper_full_params wparams = whisper_full_default_params(
          params.beam_size > 1 ? WHISPER_SAMPLING_BEAM_SEARCH
                               : WHISPER_SAMPLING_GREEDY);

      wparams.print_progress = false;
      wparams.print_special = params.print_special;
      wparams.print_realtime = false;
      wparams.print_timestamps = !params.no_timestamps;
      wparams.translate = params.translate;
      wparams.single_segment = !use_vad;
      wparams.max_tokens = params.max_tokens;
      wparams.language = params.language.c_str();
      wparams.n_threads = params.n_threads;
      wparams.beam_search.beam_size = params.beam_size;
      wparams.audio_ctx = params.audio_ctx;
      wparams.tdrz_enable = params.tinydiarize;
      wparams.temperature_inc =
          params.no_fallback ? 0.0f : wparams.temperature_inc;
      wparams.prompt_tokens =
          params.no_context ? nullptr : prompt_tokens.data();
      wparams.prompt_n_tokens = params.no_context ? 0 : prompt_tokens.size();

      if (whisper_full(ctx, wparams, pcmf32.data(), pcmf32.size()) != 0) {
        fprintf(stderr, "%s: failed to process audio\n", argv[0]);
        break;
      }

      // ---- print & broadcast results --------------------------------
      {
        if (!use_vad) {
          printf("\33[2K\r");
          printf("%s", std::string(100, ' ').c_str());
          printf("\33[2K\r");
        } else {
          const int64_t t1 = (t_last - t_start).count() / 1000000;
          const int64_t t0 =
              std::max(0.0, t1 - pcmf32.size() * 1000.0 / WHISPER_SAMPLE_RATE);
          printf("\n### Transcription %d START | t0 = %d ms | t1 = %d ms\n\n",
                 n_iter, (int)t0, (int)t1);
        }

        const int n_segments = whisper_full_n_segments(ctx);
        for (int i = 0; i < n_segments; ++i) {
          const char *text = whisper_full_get_segment_text(ctx, i);

          // --- broadcast to WebSocket clients --------------------
          {
            std::string message(text);
            if (!message.empty()) {
              std::lock_guard<std::mutex> lock(conn_mutex);
              for (auto *conn : connections) {
                conn->send_text(message);
              }
            }
          }

          // --- console output (mirrors stream.cpp) ---------------
          if (params.no_timestamps) {
            printf("%s", text);
            fflush(stdout);
            if (!params.fname_out.empty()) {
              fout << text;
            }
          } else {
            const int64_t t0 = whisper_full_get_segment_t0(ctx, i);
            const int64_t t1 = whisper_full_get_segment_t1(ctx, i);

            std::string output = "[" + to_timestamp(t0, false) + " --> " +
                                 to_timestamp(t1, false) + "]  " + text;

            if (whisper_full_get_segment_speaker_turn_next(ctx, i)) {
              output += " [SPEAKER_TURN]";
            }
            output += "\n";

            printf("%s", output.c_str());
            fflush(stdout);
            if (!params.fname_out.empty()) {
              fout << output;
            }
          }
        }

        if (!params.fname_out.empty()) {
          fout << std::endl;
        }

        if (use_vad) {
          printf("\n### Transcription %d END\n", n_iter);
        }
      }

      ++n_iter;

      if (!use_vad && (n_iter % n_new_line) == 0) {
        printf("\n");

        // Keep tail audio for next iteration (word boundary mitigation)
        pcmf32_old =
            std::vector<float>(pcmf32.end() - n_samples_keep, pcmf32.end());

        // Carry forward prompt tokens for context
        if (!params.no_context) {
          prompt_tokens.clear();
          const int n_segments = whisper_full_n_segments(ctx);
          for (int i = 0; i < n_segments; ++i) {
            const int token_count = whisper_full_n_tokens(ctx, i);
            for (int j = 0; j < token_count; ++j) {
              prompt_tokens.push_back(whisper_full_get_token_id(ctx, i, j));
            }
          }
        }
      }
      fflush(stdout);
    }
  }

  // ---- cleanup ----------------------------------------------------------
  audio.pause();
  app.stop();
  if (server_thread.joinable()) {
    server_thread.join();
  }

  whisper_print_timings(ctx);
  whisper_free(ctx);

  return 0;
}
