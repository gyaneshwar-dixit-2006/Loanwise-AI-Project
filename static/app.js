const API = "";
let token = localStorage.getItem("lw_token") || "";
let currentUser = JSON.parse(localStorage.getItem("lw_user") || "null");
let approvalChart = null;
let riskChart = null;

function init() {
  if (token && currentUser) {
    showApp();
  }
}

function switchAuthTab(tab) {
  document.getElementById("login-form").classList.toggle("hidden", tab !== "login");
  document.getElementById("register-form").classList.toggle("hidden", tab !== "register");
  document.getElementById("tab-login").className = tab === "login"
    ? "flex-1 py-2 rounded-lg text-sm font-medium bg-indigo-600 text-white"
    : "flex-1 py-2 rounded-lg text-sm font-medium text-slate-400 hover:text-white";
  document.getElementById("tab-register").className = tab === "register"
    ? "flex-1 py-2 rounded-lg text-sm font-medium bg-indigo-600 text-white"
    : "flex-1 py-2 rounded-lg text-sm font-medium text-slate-400 hover:text-white";
}

async function handleLogin(e) {
  e.preventDefault();
  const email = document.getElementById("login-email").value;
  const password = document.getElementById("login-password").value;
  await authRequest("/api/auth/login", { email, password });
}

async function instantDemoLogin() {
  const demo = {
    full_name: "Demo User",
    email: "demo@loanwise.ai",
    password: "password123",
    role: "admin",
  };
  try {
    await authRequest("/api/auth/register", demo);
  } catch {
    await authRequest("/api/auth/login", { email: demo.email, password: demo.password });
  }
}

async function handleRegister(e) {
  e.preventDefault();
  const full_name = document.getElementById("reg-name").value;
  const email = document.getElementById("reg-email").value;
  const password = document.getElementById("reg-password").value;
  const role = document.getElementById("reg-role").value;
  await authRequest("/api/auth/register", { full_name, email, password, role });
}

async function authRequest(url, body) {
  const errEl = document.getElementById("auth-error");
  errEl.classList.add("hidden");
  try {
    const res = await fetch(API + url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Authentication failed");
    token = data.access_token;
    currentUser = data.user;
    localStorage.setItem("lw_token", token);
    localStorage.setItem("lw_user", JSON.stringify(currentUser));
    showApp();
  } catch (err) {
    errEl.textContent = err.message;
    errEl.classList.remove("hidden");
  }
}

function logout() {
  localStorage.removeItem("lw_token");
  localStorage.removeItem("lw_user");
  token = "";
  currentUser = null;
  location.reload();
}

function showApp() {
  document.getElementById("auth-section").classList.add("hidden");
  document.getElementById("app-section").classList.remove("hidden");
  const navUser = document.getElementById("nav-user");
  navUser.classList.remove("hidden");
  navUser.classList.add("flex");
  document.getElementById("user-badge").textContent = `${currentUser.full_name} (${currentUser.role.toUpperCase()})`;
  loadDashboard();
}

function showTab(tabName) {
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.add("hidden"));
  document.getElementById(`tab-${tabName}`).classList.remove("hidden");
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.className = btn.dataset.tab === tabName
      ? "nav-tab px-4 py-2 rounded-lg text-sm font-medium bg-indigo-600 text-white"
      : "nav-tab px-4 py-2 rounded-lg text-sm font-medium bg-slate-900 text-slate-300 hover:bg-slate-800";
  });
  if (tabName === "dashboard") loadDashboard();
  if (tabName === "history") loadHistory();
  if (tabName === "mlops") loadMLOps();
  if (tabName === "simulator") runSimulator();
}

async function apiFetch(url, options = {}) {
  const headers = { "Authorization": `Bearer ${token}`, ...(options.headers || {}) };
  const res = await fetch(API + url, { ...options, headers });
  if (res.status === 401) logout();
  return res;
}

async function loadDashboard() {
  const res = await apiFetch("/api/analytics/summary");
  const data = await res.json();
  document.getElementById("kpi-total").textContent = data.total_applications;
  document.getElementById("kpi-approved").textContent = data.approved_count;
  document.getElementById("kpi-rejected").textContent = data.rejected_count;
  document.getElementById("kpi-prob").textContent = `${(data.average_probability * 100).toFixed(1)}%`;

  if (approvalChart) approvalChart.destroy();
  approvalChart = new Chart(document.getElementById("chart-approval"), {
    type: "doughnut",
    data: {
      labels: ["Approved", "Rejected"],
      datasets: [{ data: [data.approved_count, data.rejected_count], backgroundColor: ["#10b981", "#f43f5e"] }],
    },
  });

  if (riskChart) riskChart.destroy();
  riskChart = new Chart(document.getElementById("chart-risk"), {
    type: "bar",
    data: {
      labels: ["Low Risk", "Medium Risk", "High Risk"],
      datasets: [{
        label: "Applications",
        data: [data.risk_distribution.Low, data.risk_distribution.Medium, data.risk_distribution.High],
        backgroundColor: ["#10b981", "#f59e0b", "#f43f5e"],
      }],
    },
  });
}

async function instantEvaluate() {
  document.getElementById("app-income").value = 8500;
  document.getElementById("app-co-income").value = 2000;
  document.getElementById("app-debt").value = 600;
  document.getElementById("app-amount").value = 40000;
  document.getElementById("app-tenure").value = 60;
  document.getElementById("app-credit").value = 755;
  document.getElementById("loan-form").requestSubmit();
}

async function submitLoanApplication(e) {
  e.preventDefault();
  const payload = {
    monthly_income: Number(document.getElementById("app-income").value),
    coapplicant_income: Number(document.getElementById("app-co-income").value),
    existing_debt: Number(document.getElementById("app-debt").value),
    loan_amount: Number(document.getElementById("app-amount").value),
    loan_tenure_months: Number(document.getElementById("app-tenure").value),
    credit_score: Number(document.getElementById("app-credit").value),
    employment_type: document.getElementById("app-emp").value,
    employment_years: Number(document.getElementById("app-emp-years").value),
    education: document.getElementById("app-edu").value,
    property_area: document.getElementById("app-area").value,
  };

  const res = await apiFetch("/api/applications", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  renderPredictionCard("prediction-result", data, true);
}

function renderPredictionCard(containerId, data, isSaved) {
  const xai = data.shap_explanation || data;
  const prob = (data.approval_probability * 100).toFixed(1);
  const badgeColor = data.prediction === "Approved" ? "bg-emerald-500/20 text-emerald-300" : "bg-rose-500/20 text-rose-300";
  const dti = ((data.dti_ratio ?? data.derived_metrics?.dti_ratio ?? 0) * 100).toFixed(1);
  const itl = (data.income_to_loan_ratio ?? data.derived_metrics?.income_to_loan_ratio ?? 0).toFixed(2);

  const reasonsHtml = (xai.reasons || []).map((r) => `<li class="text-xs text-slate-300">• ${r}</li>`).join("");
  const shapHtml = (xai.shap_values || []).slice(0, 6).map((s) => {
    const pos = s.impact >= 0;
    return `<div class="flex items-center justify-between text-xs py-1 border-b border-slate-800">
      <span>${s.feature}</span>
      <span class="${pos ? "text-emerald-400" : "text-rose-400"} font-mono">${pos ? "+" : ""}${s.impact.toFixed(3)}</span>
    </div>`;
  }).join("");

  const pdfBtn = isSaved
    ? `<button onclick="downloadPDF('${data.application_id}')" class="px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-xs font-medium text-white">Download PDF Report</button>`
    : "";

  document.getElementById(containerId).innerHTML = `
    <div class="flex flex-wrap items-center justify-between gap-2">
      <div>
        <span class="px-3 py-1 rounded-full text-xs font-semibold ${badgeColor}">${data.prediction} (${prob}%)</span>
        <span class="ml-2 text-xs text-slate-400">Risk: <strong class="text-white">${data.risk_level}</strong></span>
      </div>
      ${pdfBtn}
    </div>
    <p class="text-xs text-slate-300">${data.risk_summary}</p>
    <div class="grid grid-cols-3 gap-3 text-center">
      <div class="p-2.5 rounded-lg bg-slate-950"><p class="text-[11px] text-slate-400">DTI Ratio</p><p class="text-sm font-bold">${dti}%</p></div>
      <div class="p-2.5 rounded-lg bg-slate-950"><p class="text-[11px] text-slate-400">Income/Loan</p><p class="text-sm font-bold">${itl}x</p></div>
      <div class="p-2.5 rounded-lg bg-slate-950"><p class="text-[11px] text-slate-400">Model</p><p class="text-sm font-bold">${data.model_used}</p></div>
    </div>
    <div>
      <h4 class="text-xs font-semibold text-slate-300 mb-1">Key Decision Reasons</h4>
      <ul class="space-y-1">${reasonsHtml}</ul>
    </div>
    <div>
      <h4 class="text-xs font-semibold text-slate-300 mb-1">SHAP Feature Contributions</h4>
      ${shapHtml}
    </div>
  `;
}

async function runSimulator() {
  const income = Number(document.getElementById("sim-income").value);
  const amount = Number(document.getElementById("sim-amount").value);
  const credit = Number(document.getElementById("sim-credit").value);
  const debt = Number(document.getElementById("sim-debt").value);
  const tenure = Number(document.getElementById("sim-tenure").value);

  document.getElementById("sim-income-val").textContent = `$${income.toLocaleString()}`;
  document.getElementById("sim-amount-val").textContent = `$${amount.toLocaleString()}`;
  document.getElementById("sim-credit-val").textContent = credit;
  document.getElementById("sim-debt-val").textContent = `$${debt.toLocaleString()}`;
  document.getElementById("sim-tenure-val").textContent = tenure;

  const res = await apiFetch("/api/simulator/what-if", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      monthly_income: income,
      loan_amount: amount,
      credit_score: credit,
      existing_debt: debt,
      loan_tenure_months: tenure,
    }),
  });
  const data = await res.json();
  renderPredictionCard("sim-output", data, false);
}

async function loadHistory() {
  const search = document.getElementById("filter-search").value;
  const risk = document.getElementById("filter-risk").value;
  const params = new URLSearchParams();
  if (search) params.append("search", search);
  if (risk) params.append("risk_level", risk);

  const res = await apiFetch(`/api/applications?${params.toString()}`);
  const rows = await res.json();
  const tbody = document.getElementById("history-tbody");
  tbody.innerHTML = rows.map((r) => `
    <tr class="hover:bg-slate-800/40">
      <td class="p-3 font-mono">${r.application_id}</td>
      <td class="p-3">$${r.monthly_income.toLocaleString()}</td>
      <td class="p-3">$${r.loan_amount.toLocaleString()}</td>
      <td class="p-3">${(r.dti_ratio * 100).toFixed(1)}%</td>
      <td class="p-3 font-semibold ${r.prediction === "Approved" ? "text-emerald-400" : "text-rose-400"}">${r.prediction}</td>
      <td class="p-3">${(r.approval_probability * 100).toFixed(1)}%</td>
      <td class="p-3">${r.risk_level}</td>
      <td class="p-3"><button onclick="downloadPDF('${r.application_id}')" class="text-indigo-400 hover:underline">PDF</button></td>
    </tr>
  `).join("");
}

async function downloadPDF(appId) {
  const res = await apiFetch(`/api/applications/${appId}/pdf`);
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${appId}_report.pdf`;
  a.click();
}

async function exportCSV() {
  const res = await apiFetch("/api/export/csv");
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "loanwise_applications.csv";
  a.click();
}

async function loadMLOps() {
  const [modelsRes, driftRes] = await Promise.all([
    apiFetch("/api/ml/models"),
    apiFetch("/api/ml/drift"),
  ]);
  const modelsData = await modelsRes.json();
  const driftData = await driftRes.json();

  document.getElementById("ml-comparison-tbody").innerHTML = modelsData.comparison.map((m) => `
    <tr class="${m.model_name === modelsData.best_model ? "bg-indigo-500/10 font-semibold" : ""}">
      <td class="p-2.5">${m.model_name} ${m.model_name === modelsData.best_model ? "★" : ""}</td>
      <td class="p-2.5">${(m.accuracy * 100).toFixed(2)}%</td>
      <td class="p-2.5">${(m.precision * 100).toFixed(2)}%</td>
      <td class="p-2.5">${(m.recall * 100).toFixed(2)}%</td>
      <td class="p-2.5">${(m.f1_score * 100).toFixed(2)}%</td>
      <td class="p-2.5">${m.roc_auc.toFixed(4)}</td>
    </tr>
  `).join("");

  document.getElementById("drift-badge").textContent = `${driftData.status} (${driftData.sample_count} samples)`;
  document.getElementById("drift-table-container").innerHTML = driftData.features.length
    ? driftData.features.map((f) => `<div class="flex justify-between py-1.5 border-b border-slate-800"><span>${f.feature}</span><span>Z-shift: ${f.z_score_shift} (${f.status})</span></div>`).join("")
    : "<p class='text-slate-400'>Submit at least 1 loan application to monitor live data drift against training baseline.</p>";
}

init();
