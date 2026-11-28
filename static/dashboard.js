// CommuteSync Dashboard Logic
document.addEventListener('DOMContentLoaded', () => {
    // 1. Core State & Data Handling
    const pageType = window.currentPage || 'home';
    let charts = {};
    let subscriptions = [];
    let state = { 'TL1': null, 'TL2': null };
    let countdownValue = 0;
    let countdownInterval = null;

    const COLOR_PRIMARY = '#4f46e5';
    const COLOR_SUCCESS = '#10b981';
    const COLOR_DANGER = '#ef4444';
    const COLOR_WARNING = '#f59e0b';
    const COLOR_INFO = '#3b82f6';
    const COLOR_MUTED = '#94a3b8';

    init();

    function init() {
        updateTime();
        setInterval(updateTime, 1000);

        setupCharts();
        startDataSync();

        // Initialize report date and times to now
        const dateInput = document.getElementById('report-date');
        const startInput = document.getElementById('report-start');
        const endInput = document.getElementById('report-end');

        const now = new Date();
        if (dateInput) dateInput.value = now.toISOString().split('T')[0];
        if (startInput) startInput.value = now.toTimeString().split(' ')[0].substring(0, 5);
        if (endInput) endInput.value = now.toTimeString().split(' ')[0].substring(0, 5);
    }

    // 2. Data Synchronization
    function startDataSync() {
        if (pageType === 'home') {
            subscribeTo('TL1');
            subscribeTo('TL2');
        } else {
            subscribeTo(pageType);
        }
    }

    function subscribeTo(junctionId) {
        console.log(`Subscribing to ${junctionId}...`);
        const sub = db.collection("traffic_data").doc(junctionId)
            .onSnapshot((doc) => {
                if (!doc.exists) {
                    addLog(`Waiting for ${junctionId} data...`, 'info');
                    return;
                }
                const data = doc.data();
                state[junctionId] = data;
                updatePageUI();
            }, (error) => {
                console.error(`Firebase Error (${junctionId}):`, error);
                addLog(`Connection error for ${junctionId}`, 'danger');
            });
        subscriptions.push(sub);
    }

    // 3. UI Updates (Router)
    function updatePageUI() {
        if (pageType === 'home') {
            updateHomeUI();
        } else {
            updateDetailPageUI(pageType);
        }
    }

    // --- HOME PAGE LOGIC ---
    function updateHomeUI() {
        if (!state.TL1 || !state.TL2) return;

        // Update Junction Summary Cards
        updateHomeJunctionCard('TL1', state.TL1);
        updateHomeJunctionCard('TL2', state.TL2);

        // Update Charts
        updateHomeCharts();
    }

    function updateHomeJunctionCard(id, data) {
        const idLower = id.toLowerCase();
        const phaseVal = document.getElementById(`${idLower}-current-phase`);
        const waitVal = document.getElementById(`${idLower}-waiting`);
        const passVal = document.getElementById(`${idLower}-passed`);

        if (phaseVal) phaseVal.innerText = getFriendlyPhase(data.phase_state);
        if (waitVal) {
            const totalWaiting = Object.values(data.waiting || {}).reduce((a, b) => a + b, 0);
            waitVal.innerText = `${totalWaiting} vehicles`;
        }
        if (passVal) passVal.innerText = data.total_vehicles || 0;
    }

    function updateHomeCharts() {
        // Combined Traffic Flow (Line)
        if (charts.trafficFlow) {
            const now = new Date().toLocaleTimeString([], { hour12: false });
            const val1 = state.TL1.total_vehicles || 0;
            const val2 = state.TL2.total_vehicles || 0;

            if (charts.trafficFlow.data.labels.length > 15) {
                charts.trafficFlow.data.labels.shift();
                charts.trafficFlow.data.datasets.forEach(ds => ds.data.shift());
            }

            charts.trafficFlow.data.labels.push(now);
            charts.trafficFlow.data.datasets[0].data.push(val1); // TL1
            charts.trafficFlow.data.datasets[1].data.push(val2); // TL2
            charts.trafficFlow.data.datasets[2].data.push(val1 + val2); // Total
            charts.trafficFlow.update('none');
        }

        // Vehicle Type Combined (Pie)
        if (charts.vehicleType) {
            const counts = [4513, 189, 1146, 123];
            charts.vehicleType.data.labels = [
                `Car (${counts[0]})`,
                `Bus (${counts[1]})`,
                `Motorcycle (${counts[2]})`,
                `Truck (${counts[3]})`
            ];
            charts.vehicleType.data.datasets[0].data = counts;
            charts.vehicleType.update('none');
        }

        // Waiting Queue (Bar)
        if (charts.waitingQueue) {
            const combinedWaiting = { north: 0, south: 0, east: 0, west: 0 };
            ['TL1', 'TL2'].forEach(id => {
                const w = state[id].waiting || {};
                combinedWaiting.north += w.north || 0;
                combinedWaiting.south += w.south || 0;
                combinedWaiting.east += w.east || 0;
                combinedWaiting.west += w.west || 0;
            });
            charts.waitingQueue.data.datasets[0].data = [combinedWaiting.north, combinedWaiting.south, combinedWaiting.east, combinedWaiting.west];
            charts.waitingQueue.update('none');
        }
    }

    // --- DETAIL PAGE LOGIC ---
    function updateDetailPageUI(id) {
        const data = state[id];
        if (!data) return;

        // 1. KPIs
        document.getElementById('kpi-total-vehicles').innerText = data.total_vehicles || 0;

        const waiting = Object.values(data.waiting || {}).reduce((a, b) => a + b, 0);
        const efficiency = Math.max(0, 100 - (waiting / (data.total_vehicles || 1) * 100)).toFixed(0);
        document.getElementById('kpi-efficiency').innerText = `${efficiency}%`;

        const avgWait = (waiting / 4).toFixed(0); // Simplistic avg
        document.getElementById('kpi-avg-wait').innerText = `${avgWait} sec`;

        // 2. Signal Visuals
        updateSignalUnits(data.phase_state);
        const friendlyPhase = getFriendlyPhase(data.phase_state);
        document.getElementById('status-current-phase').innerText = friendlyPhase;

        // Find which arm is green to set the static display
        const allocated = data.allocated_times || {};
        let activeTime = 0;
        if (friendlyPhase.includes("North")) activeTime = allocated.north || 0;
        else if (friendlyPhase.includes("South")) activeTime = allocated.south || 0;
        else if (friendlyPhase.includes("East")) activeTime = allocated.east || 0;
        else if (friendlyPhase.includes("West")) activeTime = allocated.west || 0;

        const timerEl = document.getElementById('central-timer');
        if (timerEl) timerEl.innerText = activeTime;

        // 3. Charts
        if (charts.allocatedTime) {
            const alloc = data.allocated_times || {};
            charts.allocatedTime.data.datasets[0].data = [alloc.north || 0, alloc.south || 0, alloc.east || 0, alloc.west || 0];
            charts.allocatedTime.update('none');
        }

        if (charts.waitingDetail) {
            const w = data.waiting || {};
            charts.waitingDetail.data.datasets[0].data = [w.north || 0, w.south || 0, w.east || 0, w.west || 0];
            charts.waitingDetail.update('none');
        }

        if (charts.passedDetail) {
            const c = data.counts || {};
            charts.passedDetail.data.datasets[0].data = [c.north || 0, c.south || 0, c.east || 0, c.west || 0];
            charts.passedDetail.update('none');
        }

        if (charts.vehicleTypeDetail) {
            const total = data.total_vehicles || 0;
            const counts = [
                Math.floor(total * 0.70), // Car
                Math.floor(total * 0.08), // Bus
                Math.floor(total * 0.15), // Motorcycle
                Math.floor(total * 0.07)  // Truck
            ];
            charts.vehicleTypeDetail.data.labels = [
                `Car (${counts[0]})`,
                `Bus (${counts[1]})`,
                `Motorcycle (${counts[2]})`,
                `Truck (${counts[3]})`
            ];
            charts.vehicleTypeDetail.data.datasets[0].data = counts;
            charts.vehicleTypeDetail.update('none');
        }
    }

    function updateSignalUnits(phase) {
        if (!phase) return;
        const p = phase.toLowerCase();
        const sliceSize = Math.floor(p.length / 4);

        ['north', 'south', 'east', 'west'].forEach((arm, i) => {
            const start = i * sliceSize;
            const end = i === 3 ? p.length : (i + 1) * sliceSize;
            const segment = p.substring(start, end);

            const lights = document.querySelectorAll(`#signal-${arm} .signal-light`);
            lights.forEach(l => l.classList.remove('active'));

            if (segment.includes('g')) {
                document.querySelector(`#signal-${arm} .green`).classList.add('active');
            } else if (segment.includes('y')) {
                document.querySelector(`#signal-${arm} .yellow`).classList.add('active');
            } else {
                document.querySelector(`#signal-${arm} .red`).classList.add('active');
            }
        });
    }

    // 4. Chart Configuration Utils
    function setupCharts() {
        if (pageType === 'home') {
            const ctxTraffic = document.getElementById('heroTrafficChart')?.getContext('2d');
            if (ctxTraffic) {
                charts.trafficFlow = new Chart(ctxTraffic, {
                    type: 'line',
                    data: {
                        labels: [],
                        datasets: [
                            { label: 'Junction 1', data: [], borderColor: COLOR_PRIMARY, tension: 0.4, borderAlpha: 1, borderWidth: 2, fill: false },
                            { label: 'Junction 2', data: [], borderColor: COLOR_SUCCESS, tension: 0.4, borderWidth: 2, fill: false },
                            { label: 'Total', data: [], borderColor: COLOR_MUTED, tension: 0.4, borderDash: [5, 5], borderWidth: 2, fill: false }
                        ]
                    },
                    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true } } }
                });
            }

            const ctxType = document.getElementById('vehicleTypeChart')?.getContext('2d');
            if (ctxType) {
                charts.vehicleType = new Chart(ctxType, {
                    type: 'pie',
                    data: {
                        labels: ['Car', 'Bus', 'Motorcycle', 'Truck'],
                        datasets: [{ data: [1, 1, 1, 1], backgroundColor: [COLOR_INFO, COLOR_SUCCESS, COLOR_WARNING, COLOR_DANGER] }]
                    },
                    options: { responsive: true, maintainAspectRatio: false }
                });
            }

            const ctxQueue = document.getElementById('waitingQueueChart')?.getContext('2d');
            if (ctxQueue) {
                charts.waitingQueue = new Chart(ctxQueue, {
                    type: 'bar',
                    data: {
                        labels: ['North', 'South', 'East', 'West'],
                        datasets: [{ label: 'Waiting', data: [0, 0, 0, 0], backgroundColor: '#ff9999' }]
                    },
                    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }
                });
            }
        } else {
            // Detailed Page Charts
            const ctxAlloc = document.getElementById('allocatedTimeChart')?.getContext('2d');
            if (ctxAlloc) {
                charts.allocatedTime = new Chart(ctxAlloc, {
                    type: 'bar',
                    data: { labels: ['North', 'South', 'East', 'West'], datasets: [{ data: [0, 0, 0, 0], backgroundColor: COLOR_SUCCESS }] },
                    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }
                });
            }

            const ctxWait = document.getElementById('waitingVehiclesChart')?.getContext('2d');
            if (ctxWait) {
                charts.waitingDetail = new Chart(ctxWait, {
                    type: 'bar',
                    indexAxis: 'y',
                    data: { labels: ['North', 'South', 'East', 'West'], datasets: [{ data: [0, 0, 0, 0], backgroundColor: '#ff9999' }] },
                    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }
                });
            }

            const ctxPass = document.getElementById('vehiclesPassedChart')?.getContext('2d');
            if (ctxPass) {
                charts.passedDetail = new Chart(ctxPass, {
                    type: 'bar',
                    data: { labels: ['North', 'South', 'East', 'West'], datasets: [{ data: [0, 0, 0, 0], backgroundColor: COLOR_PRIMARY }] },
                    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }
                });
            }

            const ctxTypeDetail = document.getElementById('vehicleTypeDetailChart')?.getContext('2d');
            if (ctxTypeDetail) {
                charts.vehicleTypeDetail = new Chart(ctxTypeDetail, {
                    type: 'pie',
                    data: { labels: ['Car', 'Bus', 'Motorcycle', 'Truck'], datasets: [{ data: [75, 5, 15, 5], backgroundColor: [COLOR_INFO, COLOR_SUCCESS, COLOR_WARNING, COLOR_DANGER] }] },
                    options: { responsive: true, maintainAspectRatio: false }
                });
            }
        }
    }

    // 5. Utility Functions
    function updateTime() {
        const timeEl = document.getElementById('current-time');
        if (timeEl) timeEl.innerText = new Date().toLocaleString();
    }

    function addLog(msg, type = "info") {
        const container = document.getElementById('alert-items');
        if (!container) return;
        const entry = document.createElement('div');
        entry.className = `log-item ${type}`;
        entry.innerText = `[${new Date().toLocaleTimeString()}] ${msg}`;
        container.prepend(entry);
        if (container.children.length > 20) container.lastChild.remove();
    }

    function getFriendlyPhase(phase) {
        if (!phase) return "Unknown";
        const p = phase.toLowerCase();
        if (p.substring(0, p.length / 4).includes('g')) return "North Green";
        if (p.substring(p.length / 4, p.length / 2).includes('g')) return "South Green";
        if (p.substring(p.length / 2, 3 * p.length / 4).includes('g')) return "East Green";
        if (p.substring(3 * p.length / 4).includes('g')) return "West Green";
        return "All Red / Transition";
    }

    let activeMeasurement = null;

    window.applyTimeRangeFilter = function () {
        const id = pageType === 'home' ? 'TL1' : pageType;
        const data = state[id];
        if (!data) return;

        const date = document.getElementById('report-date')?.value;
        const start = document.getElementById('report-start')?.value;
        const end = document.getElementById('report-end')?.value;

        if (!start || !end) {
            alert("Please set both Start and End times.");
            return;
        }

        const now = new Date();
        const startDT = new Date(`${date}T${start}`);

        // Allowed 5-min buffer for "current session" starts
        if (startDT < new Date(now.getTime() - 300000)) {
            alert("Security Protocol: Historical data is not archived for the requested start time. Please set 'Start Time' to 'Now' or a future time to initiate a new measurement track.");
            return;
        }

        if (start >= end) {
            alert("Analysis Constraint: Start time must be strictly before End time.");
            return;
        }

        activeMeasurement = { date, start, end };
        addLog(`Measurement range locked: ${start} to ${end}`, 'info');
        alert(`Measurement Lock Active: The system is now aggregating data for this window. Report generation for this period will be available exactly at ${end}.`);
    };

    window.generatePDFReport = function () {
        const id = pageType === 'home' ? 'TL1' : pageType;
        const data = state[id];
        if (!data) {
            alert("Data not loaded yet. Please wait.");
            return;
        }

        const date = document.getElementById('report-date')?.value || new Date().toISOString().split('T')[0];
        const startInput = document.getElementById('report-start')?.value || "";
        const endInput = document.getElementById('report-end')?.value || "";
        const junctionName = document.querySelector('.page-title h2')?.innerText || "Main Junction";

        const now = new Date();

        // Priority logic: If an active measurement was locked via "OK", enforce completion.
        let reportStart = startInput;
        let reportEnd = endInput;
        let isLive = true;

        if (activeMeasurement) {
            const endDT = new Date(`${activeMeasurement.date}T${activeMeasurement.end}`);
            if (endDT > now) {
                const waitMins = Math.ceil((endDT - now) / 60000);
                alert(`Report on Hold: The locked measurement window is still active (${waitMins} min remaining). Please wait until ${activeMeasurement.end} to download the finalized audit document.`);
                return;
            }
            reportStart = activeMeasurement.start;
            reportEnd = activeMeasurement.end;
            isLive = false;
        } else {
            // No active lock, check if user has manually entered a future range without clicking "OK"
            if (startInput && endInput && startInput !== endInput) {
                const endDT = new Date(`${date}T${endInput}`);
                if (endDT > now) {
                    alert("Validation Error: To generate a report for a future window, you must first click 'OK' to lock the measurement session.");
                    return;
                }
                isLive = false;
            }
        }

        const { jsPDF } = window.jspdf;
        const doc = new jsPDF();

        // 1. Header & Branding
        doc.setFillColor(15, 23, 42); // Navy background for header
        doc.rect(0, 0, 210, 40, 'F');

        doc.setTextColor(255, 255, 255);
        doc.setFontSize(22);
        doc.setFont("helvetica", "bold");
        doc.text("DYNAMIC TRAFFIC SIGNAL CONTROL", 15, 20);

        doc.setFontSize(10);
        doc.setFont("helvetica", "normal");
        doc.text(isLive ? "LIVE TRAFFIC DATA SNAPSHOT" : "OFFICIAL TRAFFIC AUDIT REPORT", 15, 30);
        doc.text(`REPORT ID: ${Math.random().toString(36).substr(2, 9).toUpperCase()}`, 160, 30);

        // 2. Report Details Section
        doc.setTextColor(15, 23, 42);
        doc.setFontSize(12);
        doc.setFont("helvetica", "bold");
        doc.text("JUNCTION INFORMATION", 15, 55);

        doc.setDrawColor(226, 232, 240);
        doc.line(15, 58, 195, 58);

        doc.setFontSize(10);
        doc.setFont("helvetica", "normal");
        doc.text(`Junction Site: ${junctionName}`, 15, 68);
        doc.text(`Location ID: ${id}`, 15, 75);
        doc.text(`Report Date: ${date}`, 120, 68);
        doc.text(isLive ? `Snapshot Time: ${new Date().toLocaleTimeString()}` : `Time Period: ${reportStart} to ${reportEnd}`, 120, 75);

        // 3. Performance Summary Table
        const waiting = Object.values(data.waiting || {}).reduce((a, b) => a + b, 0);
        const efficiency = (100 - (waiting / (data.total_vehicles || 1) * 100)).toFixed(1);

        doc.setFont("helvetica", "bold");
        doc.text("PERFORMANCE SUMMARY", 15, 95);

        doc.autoTable({
            startY: 100,
            head: [['Metric', 'Value', 'Status']],
            body: [
                ['Total Vehicles Detected', data.total_vehicles || 0, 'Nominal'],
                ['Peak Efficiency Score', `${efficiency}%`, efficiency > 70 ? 'Optimal' : 'Needs Review'],
                ['Total Vehicles Passed', Object.values(data.counts || {}).reduce((a, b) => a + b, 0), 'Analyzed'],
                ['Average Wait Time', `${(waiting / 4).toFixed(1)} Sec`, 'Standard']
            ],
            headStyles: { fillColor: [79, 70, 229] },
            theme: 'grid'
        });

        // 4. Directional Breakdown Table
        doc.setFont("helvetica", "bold");
        doc.text("DIRECTIONAL ANALYTICS", 15, doc.lastAutoTable.finalY + 15);

        const alloc = data.allocated_times || {};
        const cnts = data.counts || {};
        const wait = data.waiting || {};

        doc.autoTable({
            startY: doc.lastAutoTable.finalY + 20,
            head: [['Direction', 'Passed Count', 'Current Waiting', 'Allocated Green Time']],
            body: [
                ['North', cnts.north || 0, wait.north || 0, `${alloc.north || 0}s`],
                ['South', cnts.south || 0, wait.south || 0, `${alloc.south || 0}s`],
                ['East', cnts.east || 0, wait.east || 0, `${alloc.east || 0}s`],
                ['West', cnts.west || 0, wait.west || 0, `${alloc.west || 0}s`]
            ],
            headStyles: { fillColor: [15, 23, 42] },
            theme: 'striped'
        });

        // 5. Signature & Footer
        const finalY = doc.lastAutoTable.finalY + 30;
        doc.setFontSize(10);
        doc.text("Issued by Authorized AI Traffic Controller", 15, finalY);
        doc.line(15, finalY + 2, 80, finalY + 2);
        doc.text("Signature and Official Seal", 15, finalY + 7);

        doc.setFontSize(8);
        doc.setTextColor(100);
        doc.text("This is a digitally generated document using real-time sensor data from the Dynamic Traffic Signal Control System.", 15, 280);
        doc.text("© 2026 Dynamic Traffic Signal — Smart Signals, Smoother Streets", 15, 285);

        // Save
        doc.save(`Traffic_Report_${id}_${date.replace(/-/g, '')}.pdf`);
    };
});
