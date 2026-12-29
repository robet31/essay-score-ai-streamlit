// Konfigurasi PM2 untuk Ruang Nilai.
// Jalankan sekali:      pm2 start ecosystem.config.cjs
// Simpan daftar proses: pm2 save
// Auto-start saat login: pm2-startup install
//
// App Streamlit berjalan di port 8506 dan diekspos lewat tunnel Cloudflare
// ke https://ruangnilai.ravnxapii.dpdns.org

const path = require("path");
const PROJECT_DIR = __dirname;
const PYTHON = "C:\\Python312\\python.exe";
const CLOUDFLARED = "C:\\Program Files (x86)\\cloudflared\\cloudflared.exe";
const TOKEN_FILE = "C:\\Users\\winar\\cloudflared\\ruang-nilai.token";
const LOG_DIR = path.join(PROJECT_DIR, "logs");

module.exports = {
  apps: [
    {
      name: "ruang-nilai-app",
      cwd: PROJECT_DIR,
      script: PYTHON,
      args: [
        "-m",
        "streamlit",
        "run",
        "app.py",
        "--server.headless",
        "true",
        "--server.port",
        "8506",
        "--browser.gatherUsageStats",
        "false",
      ].join(" "),
      interpreter: "none",
      autorestart: true,
      restart_delay: 5000,
      max_restarts: 100,
      out_file: path.join(LOG_DIR, "app.log"),
      error_file: path.join(LOG_DIR, "app.err.log"),
      merge_logs: true,
      time: true,
      env: {
        PYTHONUNBUFFERED: "1",
        STREAMLIT_SERVER_HEADLESS: "true",
        STREAMLIT_BROWSER_GATHER_USAGE_STATS: "false",
      },
    },
    {
      name: "ruang-nilai-tunnel",
      cwd: PROJECT_DIR,
      script: CLOUDFLARED,
      args: ["tunnel", "run", "--token-file", TOKEN_FILE].join(" "),
      interpreter: "none",
      autorestart: true,
      restart_delay: 10000,
      max_restarts: 100,
      out_file: path.join(LOG_DIR, "tunnel.log"),
      error_file: path.join(LOG_DIR, "tunnel.err.log"),
      merge_logs: true,
      time: true,
    },
    {
      name: "ruang-nilai-update",
      cwd: PROJECT_DIR,
      script: PYTHON,
      args: [
        "-u",
        path.join(PROJECT_DIR, "tools", "auto_update.py"),
        "--loop",
      ].join(" "),
      interpreter: "none",
      autorestart: true,
      out_file: path.join(LOG_DIR, "update-task.log"),
      error_file: path.join(LOG_DIR, "update-task.err.log"),
      merge_logs: true,
      time: true,
    },
  ],
};
