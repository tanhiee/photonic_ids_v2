/* ── APP.JS ───────────────────────────────────────────────────────────────
   Interactive logic, HTML5 canvas physics MRR simulation, and Chart.js feeds
   ────────────────────────────────────────────────────────────────────────── */

// ── GLOBAL STATE ──────────────────────────────────────────────────────────
let currentMode = "benign"; // benign, ddos, portscan, zeroday

const modesConfig = {
    benign: {
        status: "SYSTEM RESONANT",
        statusClass: "cyan-glow",
        badge: "RESONATING",
        latency: "94 ps",
        temp: "298.15 K",
        power: "2.00 mW",
        carriers: "1.2e14 cm⁻³",
        color: "#00F2FE",
        networkRate: "4.6 Gb/s",
        packetSize: "128 B",
        secState: "SECURE"
    },
    ddos: {
        status: "VOLUMETRIC ATTACK DETECTED",
        statusClass: "red-glow",
        badge: "ALERT - DDoS",
        latency: "99 ps",
        temp: "318.45 K",
        power: "4.50 mW",
        carriers: "8.9e14 cm⁻³",
        color: "#FF4949",
        networkRate: "94.8 Gb/s",
        packetSize: "64 B",
        secState: "ATTACK"
    },
    portscan: {
        status: "PORT PROBING DETECTED",
        statusClass: "amber-glow",
        badge: "ALERT - SCAN",
        latency: "95 ps",
        temp: "302.20 K",
        power: "2.50 mW",
        carriers: "2.1e14 cm⁻³",
        color: "#FF9F43",
        networkRate: "14.2 Gb/s",
        packetSize: "40 B",
        secState: "WARNING"
    },
    zeroday: {
        status: "UNKNOWN ZERO-DAY ISOLATED",
        statusClass: "purple-glow",
        badge: "ISOLATION - DBSCAN",
        latency: "105 ps",
        temp: "305.80 K",
        power: "3.20 mW",
        carriers: "4.5e14 cm⁻³",
        color: "#9B59B6",
        networkRate: "22.1 Gb/s",
        packetSize: "185 B",
        secState: "ISOLATE"
    }
};

// ── DOM ELEMENTS ──────────────────────────────────────────────────────────
const systemStatusEl = document.getElementById("system-status");
const miniLatencyEl = document.getElementById("mini-latency");
const coreBadgeEl = document.getElementById("core-state-badge");
const metricTempEl = document.getElementById("metric-temp");
const metricPowerEl = document.getElementById("metric-power");
const metricCarriersEl = document.getElementById("metric-carriers");
const streamRateEl = document.getElementById("stream-rate");
const streamSizeEl = document.getElementById("stream-size");

const btnBenign = document.getElementById("btn-benign");
const btnDdos = document.getElementById("btn-ddos");
const btnPortscan = document.getElementById("btn-portscan");
const btnZeroday = document.getElementById("btn-zeroday");

// ── PLAYBOOKS & THREAT MITIGATION LIFE-CYCLE ──────────────────────────────
const playbooks = {
    benign: {
        title: "Kịch bản: Bình Thường (Benign Traffic)",
        text: "Lưu lượng truy cập hoàn toàn bình thường. Xung ánh sáng đi qua lõi xử lý quang học mà không gây kích thích nhiệt (TO) hay carrier (FCD). Hệ thống mở cổng xanh cho phép toàn bộ gói tin đi thẳng tới Máy Chủ Thật với độ trễ 0ms.",
        status: "AN TOÀN",
        statusClass: "green-glow",
        action: "CHO QUA",
        actionClass: "cyan-glow",
        delay: "0.0 ns",
        ingressText: "Benign Stream",
        defenseStatus: "Cổng Mở (Pass)",
        serverStatus: "Hoạt động ổn định",
        quarantineStatus: "Trống",
        gateIcon: "fa-door-open"
    },
    ddos: {
        title: "Kịch bản: Tấn Công DDoS (DDoS Flood)",
        text: "Kẻ địch bơm hàng triệu gói tin nhằm làm tràn băng thông. Năng lượng ánh sáng cực lớn làm chip quang học nóng lên dữ dội (hiệu ứng Thermo-Optic). AI nhận diện bất thường trong 94 picoseconds, kích hoạt lá chắn bảo vệ, lập tức 'chặn lọc' và hấp thụ toàn bộ gói tin đỏ độc hại, chỉ cho phép một lượng nhỏ truy cập sạch đi qua để duy trì kết nối của người dùng thật.",
        status: "NGUY HIỂM",
        statusClass: "red-glow",
        action: "HẤP THỤ & CHẶN LỌC",
        actionClass: "red-glow",
        delay: "0.094 ns",
        ingressText: "DDoS Flood Stream",
        defenseStatus: "Kích Hoạt Lá Chắn (Rate Limit)",
        serverStatus: "Băng thông sạch (An toàn)",
        quarantineStatus: "Hấp thụ 99.8%",
        gateIcon: "fa-shield-virus"
    },
    portscan: {
        title: "Kịch bản: Quét Cổng Hệ Thống (PortScan Sweep)",
        text: "Kẻ tấn công quét tuần tự các cổng dịch vụ để tìm lỗ hổng. Hệ thống nhận diện tần số quét đều đặn, kích hoạt kịch bản phòng thủ 'Đánh Lừa': Tự động mở cổng phụ chuyển hướng toàn bộ lưu lượng quét sang một máy chủ mồi (Honeypot) cô lập, giữ an toàn tuyệt đối cho Máy Chủ Thật mà kẻ tấn công không hề hay biết.",
        status: "CẢNH BÁO",
        statusClass: "amber-glow",
        action: "CHUYỂN HƯỚNG MỒI NHỬ",
        actionClass: "amber-glow",
        delay: "0.12 ns",
        ingressText: "Port Sweep Probes",
        defenseStatus: "Mở Cổng Honeypot",
        serverStatus: "Hoàn toàn ẩn mình",
        quarantineStatus: "Cách ly xâm nhập",
        gateIcon: "fa-share-nodes"
    },
    zeroday: {
        title: "Kịch bản: Mã Độc Lạ (Zero-Day Infiltration)",
        text: "Cuộc tấn công sử dụng biến thể mã độc hoàn toàn mới chưa từng có chữ ký nhận dạng. Thuật toán DBSCAN phân tích trạng thái ánh sáng 64 chiều, nhận thấy điểm dữ liệu này văng ra xa khỏi cụm an toàn. Hệ thống lập tức kích hoạt 'Lồng cách ly' màu tím, nhốt gói tin lạ này vào môi trường chạy thử (Sandbox) để theo dõi hành vi, ngăn chặn triệt để nguy cơ lây nhiễm hệ thống.",
        status: "DỊ THƯỜNG",
        statusClass: "purple-glow",
        action: "LỒNG CÁCH LY CHẠY THỬ",
        actionClass: "purple-glow",
        delay: "0.18 ns",
        ingressText: "Unknown Threat Profile",
        defenseStatus: "Cách Ly DBSCAN",
        serverStatus: "Hoạt động bình thường",
        quarantineStatus: "Cách ly Sandbox",
        gateIcon: "fa-ban"
    }
};

const updateDefensePipeline = (mode) => {
    const playbook = playbooks[mode];
    const config = modesConfig[mode];
    
    // Update texts
    document.getElementById("expl-scenario-title").innerText = playbook.title;
    document.getElementById("expl-scenario-text").innerText = playbook.text;
    
    const metricStatus = document.getElementById("expl-metric-status");
    metricStatus.innerText = playbook.status;
    metricStatus.className = `value ${playbook.statusClass}`;
    
    const metricAction = document.getElementById("expl-metric-action");
    metricAction.innerText = playbook.action;
    metricAction.className = `value ${playbook.actionClass}`;
    
    document.getElementById("expl-metric-delay").innerText = playbook.delay;
    
    document.getElementById("status-ingress").innerText = playbook.ingressText;
    document.getElementById("status-defense").innerText = playbook.defenseStatus;
    document.getElementById("status-server").innerText = playbook.serverStatus;
    document.getElementById("status-quarantine").innerText = playbook.quarantineStatus;
    
    // Update gate icon
    const gateIconContainer = document.getElementById("gate-icon-container");
    gateIconContainer.innerHTML = `<i class="fa-solid ${playbook.gateIcon}"></i>`;
    
    // Reset and apply node style classes
    const nodes = ["ingress", "reservoir", "classifier", "defense", "server", "quarantine"];
    nodes.forEach(nodeId => {
        const nodeEl = document.getElementById(`node-${nodeId}`);
        if (!nodeEl) return;
        
        nodeEl.classList.remove("nominal", "threat-ddos", "threat-portscan", "threat-zeroday", "active");
        
        if (mode === "benign") {
            nodeEl.classList.add("nominal");
        } else {
            if (nodeId === "ingress" || nodeId === "reservoir" || nodeId === "classifier" || nodeId === "defense") {
                nodeEl.classList.add(`threat-${mode}`);
            } else if (nodeId === "server") {
                nodeEl.classList.add("nominal");
            } else if (nodeId === "quarantine") {
                nodeEl.classList.add(`threat-${mode}`);
            }
        }
    });
    
    // Custom glowing packet dot style rules injector
    const packetStyleId = "dynamic-packet-styles";
    let packetStyleEl = document.getElementById(packetStyleId);
    if (!packetStyleEl) {
        packetStyleEl = document.createElement("style");
        packetStyleEl.id = packetStyleId;
        document.head.appendChild(packetStyleEl);
    }
    
    const packetColor = config.color;
    const packetUp = document.getElementById("packet-up");
    const packetDown = document.getElementById("packet-down");
    
    if (mode === "benign") {
        packetUp.style.display = "block";
        packetDown.style.display = "none";
    } else if (mode === "ddos") {
        packetUp.style.display = "block";
        packetDown.style.display = "block";
    } else {
        packetUp.style.display = "none";
        packetDown.style.display = "block";
    }
    
    packetStyleEl.innerHTML = `
        .packet-dot {
            background-color: ${packetColor} !important;
            box-shadow: 0 0 10px ${packetColor} !important;
        }
        #packet-up {
            background-color: #00F2FE !important;
            box-shadow: 0 0 10px #00F2FE !important;
        }
        #packet-down {
            background-color: ${mode === "benign" ? "#00F2FE" : config.color} !important;
            box-shadow: 0 0 10px ${mode === "benign" ? "#00F2FE" : config.color} !important;
        }
    `;
};

// ── BUTTON CLICK HANDLERS & SETMODE ──────────────────────────────────────
const setMode = (mode) => {
    currentMode = mode;
    const config = modesConfig[mode];
    
    // Update active class on buttons
    [btnBenign, btnDdos, btnPortscan, btnZeroday].forEach(btn => btn.classList.remove("active"));
    document.getElementById(`btn-${mode}`).classList.add("active");

    // Update Header and Metrics
    systemStatusEl.innerText = config.status;
    systemStatusEl.className = `status-text ${mode}-text-glow`;
    
    systemStatusEl.style.textShadow = `0 0 10px ${config.color}55`;
    systemStatusEl.style.color = config.color;
    
    miniLatencyEl.innerText = config.latency;
    miniLatencyEl.style.color = config.color;
    
    coreBadgeEl.innerText = config.badge;
    coreBadgeEl.style.borderColor = config.color;
    coreBadgeEl.style.color = config.color;
    coreBadgeEl.style.background = `${config.color}0D`;
    
    metricTempEl.innerText = config.temp;
    metricPowerEl.innerText = config.power;
    metricCarriersEl.innerText = config.carriers;
    streamRateEl.innerText = config.networkRate;
    streamSizeEl.innerText = config.packetSize;

    // Reset charts
    resetCharts(mode);
    
    // Update interactive defense pipeline
    updateDefensePipeline(mode);
};

btnBenign.addEventListener("click", () => setMode("benign"));
btnDdos.addEventListener("click", () => setMode("ddos"));
btnPortscan.addEventListener("click", () => setMode("portscan"));
btnZeroday.addEventListener("click", () => setMode("zeroday"));

// ── TAB SWITCHER LOGIC ──────────────────────────────────────────────────────
const tabBtnPhysical = document.getElementById("tab-btn-physical");
const tabBtnDefense = document.getElementById("tab-btn-defense");
const viewPhysical = document.getElementById("view-physical");
const viewDefense = document.getElementById("view-defense");

const switchTab = (tab) => {
    if (tab === "physical") {
        tabBtnPhysical.classList.add("active");
        tabBtnDefense.classList.remove("active");
        viewPhysical.classList.add("active");
        viewDefense.classList.remove("active");
        
        // Force chart size updates so they scale perfectly
        if (isChartJS) {
            networkChart.resize();
            scatterChart.resize();
        } else {
            if (window.drawCustomNetworkChart) window.drawCustomNetworkChart();
            if (window.drawCustomScatterChart) window.drawCustomScatterChart();
        }
    } else {
        tabBtnPhysical.classList.remove("active");
        tabBtnDefense.classList.add("active");
        viewPhysical.classList.remove("active");
        viewDefense.classList.add("active");
    }
};

tabBtnPhysical.addEventListener("click", () => switchTab("physical"));
tabBtnDefense.addEventListener("click", () => switchTab("defense"));

// Add CSS helpers dynamically for dynamic text glow
const style = document.createElement('style');
style.innerHTML = `
    .benign-text-glow { color: #00F2FE; text-shadow: 0 0 10px rgba(0, 242, 254, 0.4); }
    .ddos-text-glow { color: #FF4949; text-shadow: 0 0 10px rgba(255, 73, 73, 0.4); }
    .portscan-text-glow { color: #FF9F43; text-shadow: 0 0 10px rgba(255, 159, 67, 0.4); }
    .zeroday-text-glow { color: #9B59B6; text-shadow: 0 0 10px rgba(155, 89, 182, 0.4); }
`;
document.head.appendChild(style);

const hexToRgba = (hex, alpha) => {
    const rgb = hexToRgb(hex);
    return `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${alpha})`;
};

const isChartJS = typeof Chart !== 'undefined';
let networkChart, scatterChart;

// ── CHART DATA ─────────────────────────────────────────────────────────────
let networkData = Array(30).fill(4.6);
let networkTimeline = Array(30).fill("");

const benignPoints = Array.from({ length: 45 }, () => ({
    x: 10 + Math.random() * 18,
    y: 35 + Math.random() * 20
}));

const ddosPoints = Array.from({ length: 30 }, () => ({
    x: 75 + Math.random() * 15,
    y: 70 + Math.random() * 18
}));

const portscanPoints = Array.from({ length: 25 }, () => ({
    x: 50 + Math.random() * 15,
    y: 20 + Math.random() * 15
}));

const zerodayPoints = Array.from({ length: 15 }, () => ({
    x: 82 + Math.random() * 8,
    y: 22 + Math.random() * 10
}));

// ── INITIALIZE CHARTS (CHART.JS OR CUSTOM CANVAS FALLBACK) ──────────────────
if (isChartJS) {
    const ctxNetwork = document.getElementById("networkChart").getContext("2d");
    networkChart = new Chart(ctxNetwork, {
        type: 'line',
        data: {
            labels: networkTimeline,
            datasets: [{
                label: 'Throughput (Gb/s)',
                data: networkData,
                borderColor: '#00F2FE',
                borderWidth: 2,
                pointRadius: 0,
                fill: true,
                backgroundColor: 'rgba(0, 242, 254, 0.04)',
                tension: 0.35
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: { display: false },
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.02)' },
                    ticks: { color: '#4A5568', font: { size: 9 } },
                    min: 0,
                    max: 120
                }
            }
        }
    });

    const ctxScatter = document.getElementById("scatterChart").getContext("2d");
    scatterChart = new Chart(ctxScatter, {
        type: 'scatter',
        data: {
            datasets: [
                {
                    label: 'Benign',
                    data: benignPoints,
                    backgroundColor: 'rgba(0, 242, 254, 0.65)',
                    borderColor: '#00F2FE',
                    borderWidth: 1,
                    pointRadius: 4.5
                },
                {
                    label: 'DDoS Blast',
                    data: ddosPoints,
                    backgroundColor: 'rgba(255, 73, 73, 0.65)',
                    borderColor: '#FF4949',
                    borderWidth: 1,
                    pointRadius: 4.5
                },
                {
                    label: 'PortScan',
                    data: portscanPoints,
                    backgroundColor: 'rgba(255, 159, 67, 0.65)',
                    borderColor: '#FF9F43',
                    borderWidth: 1,
                    pointRadius: 4.5
                },
                {
                    label: 'Zero-Day (Isolated)',
                    data: [],
                    backgroundColor: 'rgba(155, 89, 182, 0.85)',
                    borderColor: '#9B59B6',
                    borderWidth: 1,
                    pointRadius: 5.5
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.02)' },
                    ticks: { color: '#4A5568', font: { size: 9 } },
                    min: 0,
                    max: 100
                },
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.02)' },
                    ticks: { color: '#4A5568', font: { size: 9 } },
                    min: 0,
                    max: 100
                }
            }
        }
    });
} else {
    // ── HIGH-FIDELITY CUSTOM CANVAS CHARTS DRAWERS ─────────────────────────
    const drawCustomNetworkChart = () => {
        const canvasObj = document.getElementById("networkChart");
        if (!canvasObj) return;
        
        const dpr = window.devicePixelRatio || 1;
        const rect = canvasObj.getBoundingClientRect();
        canvasObj.width = rect.width * dpr;
        canvasObj.height = rect.height * dpr;
        
        const ctxC = canvasObj.getContext("2d");
        ctxC.scale(dpr, dpr);
        
        const width = rect.width;
        const height = rect.height;
        ctxC.clearRect(0, 0, width, height);
        
        // Draw Grid Lines
        ctxC.strokeStyle = "rgba(255, 255, 255, 0.03)";
        ctxC.lineWidth = 1;
        for (let i = 1; i < 5; i++) {
            const y = (height / 5) * i;
            ctxC.beginPath();
            ctxC.moveTo(0, y);
            ctxC.lineTo(width, y);
            ctxC.stroke();
        }
        
        // Draw glowing line chart
        const activeColor = modesConfig[currentMode].color;
        ctxC.strokeStyle = activeColor;
        ctxC.lineWidth = 2;
        ctxC.shadowBlur = 8;
        ctxC.shadowColor = activeColor;
        
        ctxC.beginPath();
        const dataLen = networkData.length;
        for (let i = 0; i < dataLen; i++) {
            const x = (width / (dataLen - 1)) * i;
            const val = networkData[i];
            const y = height - (val / 120) * height;
            
            if (i === 0) {
                ctxC.moveTo(x, y);
            } else {
                ctxC.lineTo(x, y);
            }
        }
        ctxC.stroke();
        ctxC.shadowBlur = 0;
        
        // Area fill
        ctxC.fillStyle = hexToRgba(activeColor, 0.05);
        ctxC.lineTo(width, height);
        ctxC.lineTo(0, height);
        ctxC.closePath();
        ctxC.fill();
    };

    const drawCustomScatterChart = () => {
        const canvasObj = document.getElementById("scatterChart");
        if (!canvasObj) return;
        
        const dpr = window.devicePixelRatio || 1;
        const rect = canvasObj.getBoundingClientRect();
        canvasObj.width = rect.width * dpr;
        canvasObj.height = rect.height * dpr;
        
        const ctxC = canvasObj.getContext("2d");
        ctxC.scale(dpr, dpr);
        
        const width = rect.width;
        const height = rect.height;
        ctxC.clearRect(0, 0, width, height);
        
        // Grid lines
        ctxC.strokeStyle = "rgba(255, 255, 255, 0.03)";
        ctxC.lineWidth = 1;
        for (let i = 1; i < 5; i++) {
            const x = (width / 5) * i;
            const y = (height / 5) * i;
            
            ctxC.beginPath();
            ctxC.moveTo(x, 0);
            ctxC.lineTo(x, height);
            ctxC.stroke();
            
            ctxC.beginPath();
            ctxC.moveTo(0, y);
            ctxC.lineTo(width, y);
            ctxC.stroke();
        }
        
        const drawPoints = (points, color, glow) => {
            ctxC.fillStyle = color;
            if (glow) {
                ctxC.shadowBlur = 8;
                ctxC.shadowColor = color;
            } else {
                ctxC.shadowBlur = 0;
            }
            
            points.forEach(pt => {
                const px = (pt.x / 100) * width;
                const py = height - (pt.y / 100) * height;
                
                ctxC.beginPath();
                ctxC.arc(px, py, 4, 0, Math.PI * 2);
                ctxC.fill();
            });
            ctxC.shadowBlur = 0;
        };
        
        drawPoints(benignPoints, "rgba(0, 242, 254, 0.7)", false);
        drawPoints(ddosPoints, "rgba(255, 73, 73, 0.7)", false);
        drawPoints(portscanPoints, "rgba(255, 159, 67, 0.7)", false);
        
        if (currentMode === "zeroday") {
            drawPoints(zerodayPoints, "rgba(155, 89, 182, 0.95)", true);
            
            // DBSCAN pulsing envelope
            ctxC.beginPath();
            const cx = (86 / 100) * width;
            const cy = height - (27 / 100) * height;
            const r = 24 + 4 * Math.sin(Date.now() * 0.005);
            
            ctxC.arc(cx, cy, r, 0, Math.PI * 2);
            ctxC.strokeStyle = "rgba(155, 89, 182, 0.5)";
            ctxC.lineWidth = 1.5;
            ctxC.setLineDash([4, 4]);
            ctxC.shadowBlur = 10;
            ctxC.shadowColor = "#9B59B6";
            ctxC.stroke();
            ctxC.setLineDash([]);
            ctxC.shadowBlur = 0;
        }
    };
    
    // Assign to window for global access
    window.drawCustomNetworkChart = drawCustomNetworkChart;
    window.drawCustomScatterChart = drawCustomScatterChart;
    
    // Handle scale resizing
    window.addEventListener("resize", () => {
        drawCustomNetworkChart();
        drawCustomScatterChart();
    });
    
    // Initial draw
    setTimeout(() => {
        drawCustomNetworkChart();
        drawCustomScatterChart();
    }, 100);
}

const resetCharts = (mode) => {
    if (isChartJS) {
        if (mode === "zeroday") {
            scatterChart.data.datasets[3].data = zerodayPoints;
        } else {
            scatterChart.data.datasets[3].data = [];
        }
        scatterChart.update();
    } else {
        if (window.drawCustomScatterChart) {
            window.drawCustomScatterChart();
        }
    }
};


// ── PERIODIC UPDATE OF NETWORK STREAM DATA POINTS ──────────────────────────
setInterval(() => {
    let nextVal = 4.6;
    if (currentMode === "benign") {
        nextVal = 4.0 + Math.random() * 1.5;
    } else if (currentMode === "ddos") {
        nextVal = 85.0 + Math.random() * 20.0;
    } else if (currentMode === "portscan") {
        nextVal = 10.0 + (Math.random() < 0.2 ? Math.random() * 15.0 : Math.random() * 3.0);
    } else if (currentMode === "zeroday") {
        nextVal = 18.0 + Math.random() * 6.0;
    }
    
    networkData.push(nextVal);
    networkData.shift();
    
    if (isChartJS) {
        networkChart.data.datasets[0].data = [...networkData];
        networkChart.data.datasets[0].borderColor = modesConfig[currentMode].color;
        networkChart.data.datasets[0].backgroundColor = hexToRgba(modesConfig[currentMode].color, 0.04);
        networkChart.update();
    } else {
        if (window.drawCustomNetworkChart) {
            window.drawCustomNetworkChart();
        }
    }
}, 250);


// ── PHOTONIC RESERVOIR CANVAS SIMULATOR ───────────────────────────────────
const canvas = document.getElementById("reservoirCanvas");
const ctx = canvas.getContext("2d");

const gridRows = 8;
const gridCols = 8;
const spacing = 52;
const offset = 62;
const baseRingRadius = 15;

// Build micro-rings network structure
let rings = [];
for (let r = 0; r < gridRows; r++) {
    for (let c = 0; c < gridCols; c++) {
        rings.push({
            id: r * gridCols + c,
            x: offset + c * spacing,
            y: offset + r * spacing,
            temperature: 298.15,
            carriers: 1.2e14,
            intensity: 0.1,
            phase: Math.random() * Math.PI * 2,
            pulseWave: 0.0
        });
    }
}

// Spark particles ejecting under FCD carriers
let sparks = [];
const triggerSpark = (x, y) => {
    sparks.push({
        x: x,
        y: y,
        vx: (Math.random() - 0.5) * 4,
        vy: (Math.random() - 0.5) * 4,
        life: 1.0,
        decay: 0.04 + Math.random() * 0.03
    });
};

// Pulse wave triggers (laser beams moving between nodes)
let lasers = [];
const triggerLaser = (x1, y1, x2, y2, color) => {
    lasers.push({
        x1: x1,
        y1: y1,
        x2: x2,
        y2: y2,
        progress: 0.0,
        speed: 0.05 + Math.random() * 0.05,
        color: color
    });
};

// DBSCAN dynamic envelope pulsating radius
let dbscanRadius = 0;
let dbscanPulseDir = 1;

// ── SIMULATION DRAW LOOP (60 FPS) ────────────────────────────────────────
const drawReservoir = () => {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const modeConfig = modesConfig[currentMode];
    
    // Waveguides (Laser channels grid)
    ctx.strokeStyle = "rgba(255, 255, 255, 0.02)";
    ctx.lineWidth = 2;
    for (let i = 0; i < gridRows; i++) {
        // Horizontal waveguides
        ctx.beginPath();
        ctx.moveTo(offset, offset + i * spacing);
        ctx.lineTo(offset + (gridCols - 1) * spacing, offset + i * spacing);
        ctx.stroke();

        // Vertical waveguides
        ctx.beginPath();
        ctx.moveTo(offset + i * spacing, offset);
        ctx.lineTo(offset + i * spacing, offset + (gridRows - 1) * spacing);
        ctx.stroke();
    }

    // Dynamic Lasers rendering
    lasers.forEach((l, index) => {
        l.progress += l.speed;
        if (l.progress >= 1.0) {
            lasers.splice(index, 1);
            return;
        }
        
        const lx = l.x1 + (l.x2 - l.x1) * l.progress;
        const ly = l.y1 + (l.y2 - l.y1) * l.progress;
        
        ctx.beginPath();
        ctx.arc(lx, ly, 3, 0, Math.PI * 2);
        ctx.fillStyle = l.color;
        ctx.shadowBlur = 10;
        ctx.shadowColor = l.color;
        ctx.fill();
        ctx.shadowBlur = 0; // reset
    });

    // Animate and draw 64 rings
    rings.forEach((ring) => {
        ring.phase += 0.08;
        
        // Physics modulation based on Scenario mode
        if (currentMode === "benign") {
            ring.intensity = 0.4 + Math.sin(ring.phase) * 0.15;
            ring.temperature = 298.15 + Math.sin(ring.phase + ring.id) * 0.4;
            // Spawn casual laser pulses smoothly
            if (Math.random() < 0.0006) {
                const neighbor = rings[Math.min(rings.length - 1, ring.id + 1)];
                triggerLaser(ring.x, ring.y, neighbor.x, neighbor.y, varColor());
            }
        } 
        else if (currentMode === "ddos") {
            ring.intensity = 0.85 + Math.sin(ring.phase * 2) * 0.15;
            ring.temperature = 318.45 + Math.sin(ring.phase) * 1.5;
            // Spawn continuous lasers rapidly
            if (Math.random() < 0.015) {
                const step = Math.random() < 0.5 ? 1 : 8;
                const neighbor = rings[Math.min(rings.length - 1, ring.id + step)];
                triggerLaser(ring.x, ring.y, neighbor.x, neighbor.y, modeConfig.color);
            }
            // Trigger carrier dispersion sparks ejections
            if (Math.random() < 0.08) {
                triggerSpark(ring.x, ring.y);
            }
        } 
        else if (currentMode === "portscan") {
            // sequential sweeping waves
            const scanWave = Math.sin((ring.x + ring.y) * 0.02 - Date.now() * 0.006);
            ring.intensity = scanWave > 0.6 ? 0.9 : 0.2;
            ring.temperature = 302.20 + (scanWave > 0.6 ? 2.5 : 0.0);
            if (scanWave > 0.8 && Math.random() < 0.005) {
                triggerLaser(ring.x, ring.y, ring.x + spacing, ring.y, modeConfig.color);
            }
        } 
        else if (currentMode === "zeroday") {
            // spiral pattern
            const radius = Math.sqrt(Math.pow(ring.x - 240, 2) + Math.pow(ring.y - 240, 2));
            const spiral = Math.sin(radius * 0.05 - Date.now() * 0.004);
            ring.intensity = spiral > 0.5 ? 0.8 : 0.25;
            ring.temperature = 305.80 + (spiral > 0.5 ? 1.8 : 0.0);
            if (spiral > 0.7 && Math.random() < 0.008) {
                triggerLaser(ring.x, ring.y, ring.x, ring.y + spacing, modeConfig.color);
            }
        }

        // Draw physical ring body
        ctx.beginPath();
        ctx.arc(ring.x, ring.y, baseRingRadius, 0, Math.PI * 2);
        
        // Heat temperature glow mapping: warmer = redder core
        const redWeight = Math.min(1.0, Math.max(0.0, (ring.temperature - 298.15) / 20.0));
        ctx.strokeStyle = blendColors(modeConfig.color, "#FF0000", redWeight);
        ctx.lineWidth = ring.intensity * 4.5 + 1.0;
        
        // Add neon glow blur to active rings
        ctx.shadowBlur = ring.intensity * 12;
        ctx.shadowColor = modeConfig.color;
        ctx.stroke();
        ctx.shadowBlur = 0; // reset

        // Draw micro carrier index shifting core dot inside ring
        ctx.beginPath();
        ctx.arc(ring.x, ring.y, 2.5, 0, Math.PI * 2);
        ctx.fillStyle = blendColors("#00F2FE", "#FFFFFF", ring.intensity);
        ctx.fill();
    });

    // Draw spark particles
    sparks.forEach((s, index) => {
        s.x += s.vx;
        s.y += s.vy;
        s.life -= s.decay;
        if (s.life <= 0) {
            sparks.splice(index, 1);
            return;
        }
        ctx.beginPath();
        ctx.arc(s.x, s.y, 2 * s.life, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(0, 242, 254, ${s.life})`;
        ctx.fill();
    });

    // If Zero-Day mode: Draw a beautiful glowing DBSCAN bounding envelope isolating zero-day cluster
    if (currentMode === "zeroday") {
        dbscanRadius += 0.15 * dbscanPulseDir;
        if (dbscanRadius > 45 || dbscanRadius < 0) {
            dbscanPulseDir *= -1;
        }
        
        ctx.beginPath();
        ctx.arc(320, 280, 85 + dbscanRadius, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(155, 89, 182, 0.4)";
        ctx.lineWidth = 2.5;
        ctx.setLineDash([8, 8]); // Dashed scan line
        ctx.shadowBlur = 20;
        ctx.shadowColor = "#9B59B6";
        ctx.stroke();
        ctx.shadowBlur = 0; // reset
        ctx.setLineDash([]); // reset

        // Animate a pulsing DBSCAN flag text
        ctx.font = "bold 10px Outfit";
        ctx.fillStyle = "#9B59B6";
        ctx.textAlign = "center";
        ctx.fillText("DBSCAN DETECTED CLUSTER OUTLIER", 320, 180);
    }

    requestAnimationFrame(drawReservoir);
};

// Color utility helpers
const varColor = () => {
    return currentMode === "benign" ? "#00F2FE" : modesConfig[currentMode].color;
};

const blendColors = (color1, color2, weight) => {
    // Hex to RGB
    const c1 = hexToRgb(color1);
    const c2 = hexToRgb(color2);
    
    const r = Math.round(c1.r + (c2.r - c1.r) * weight);
    const g = Math.round(c1.g + (c2.g - c1.g) * weight);
    const b = Math.round(c1.b + (c2.b - c1.b) * weight);
    
    return `rgb(${r}, ${g}, ${b})`;
};

const hexToRgb = (hex) => {
    const shorthandRegex = /^#?([a-f\d])([a-f\d])([a-f\d])$/i;
    hex = hex.replace(shorthandRegex, (m, r, g, b) => r + r + g + g + b + b);
    const result = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex);
    return result ? {
        r: parseInt(result[1], 16),
        g: parseInt(result[2], 16),
        b: parseInt(result[3], 16)
    } : { r: 0, g: 0, b: 0 };
};

// Start visual loop
requestAnimationFrame(drawReservoir);

// Initialize with benign mode
setMode("benign");
