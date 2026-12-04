(() => {
  const I18N = {
    en: {
      pageTitle: "Singapore East PM2.5 Forecast",
      appTitle: "Singapore East PM2.5 Forecast",
      appSubtitle: "East Singapore 1–6h Air Quality Forecasting",
      tabHistorical: "Historical Range",
      tabHistoricalSub: "2017–2024 (Train / Val / Test)",
      tabCustom: "Any Date & Custom",
      tabCustomSub: "Outside Dataset / Future",
      histHeading: "Select Forecast Period (Train / Validation / Test)",
      labelStart: "Start Time (SGT)",
      labelEnd: "End Time (SGT)",
      labelHorizon: "Chart Horizon",
      btnRunRange: "Run Forecast",
      metricOrigins: "Origins",
      metricMse: "6h Overall MSE",
      metricRmse: "6h Overall RMSE",
      metricMae: "6h Overall MAE",
      rangeChartDefault: "Predicted vs Actual",
      rangeChartHint: "Click any point on the chart to inspect its full 24h observed history and 1–6h forecast trajectory below.",
      legendActual: "Actual",
      legendPred: "Predicted",
      emptyRange: "Select a time period and click Run Forecast.",
      focusDefaultTitle: "Origin Trajectory (24h History → 6h Forecast)",
      focusDefaultSub: "Click any point in the period chart above to update.",
      legendHist24: "Past 24h Observed",
      legendFutureActual: "Next 6h Actual",
      legendFuturePred: "Next 6h Predicted",
      colStep: "Step",
      colTime: "Time (SGT)",
      colPred: "Pred",
      colActual: "Actual",
      colError: "Error",
      colBand: "Band",
      customHeading: "Forecast Any Date & Time (Outside Dataset)",
      customHint: "Pick any date and time (e.g., today or future dates). Calendar features are computed dynamically and passed to the same best model.",
      labelOrigin: "Forecast Origin (SGT)",
      labelWindow: "Forecast Window",
      labelEastCurrent: "Current East PM2.5 (µg/m³)",
      labelEastTrend: "24h Change Trend (µg/m³)",
      labelRegOffset: "Other Regions Offset (µg/m³)",
      labelTemp: "Temperature (°C)",
      labelHumidity: "Humidity (%)",
      labelWindSpeed: "Wind Speed (m/s)",
      labelWindDir: "Wind Direction (°)",
      labelRain: "Hourly Rainfall (mm)",
      advSummary: "Advanced: Paste Custom 24h East PM2.5 Sequence (Optional)",
      advLabel: "24 comma-separated values from t-23h to t0 (leave blank to auto-generate from current value & trend)",
      advPlaceholder: "e.g., 12, 13, 13, 14, ... (24 numbers)",
      btnRunCustom: "Generate Forecast",
      customChartDefault: "Custom Forecast",
      customChartHint: "Solid teal line shows direct 1–6h model output; dashed purple line (>6h) shows 6h roll-forward extension assuming constant weather.",
      legendInput24: "24h Input History",
      legendDirect: "Direct (+1–6h)",
      legendRoll: "Roll-forward (>6h)",
      emptyCustom: "Configure the time and conditions, then click Generate Forecast.",
      colForecastTime: "Forecast Time (SGT)",
      colPm25: "PM2.5 (µg/m³)",
      colMethod: "Mode",
      footerLeft: "Singapore Air Quality Forecasting · East Region PM2.5 (1–6h Direct Model)",
      horizonOptions: ["+1h (1 hour ahead)", "+2h (2 hours ahead)", "+3h (3 hours ahead)", "+4h (4 hours ahead)", "+5h (5 hours ahead)", "+6h (6 hours ahead)"],
      windowOptions: {
        6: "Next 6 hours (Direct)",
        12: "Next 12 hours (6h Direct + Roll-forward)",
        18: "Next 18 hours (6h Direct + Roll-forward)",
        24: "Next 24 hours (6h Direct + Roll-forward)",
      },
      splits: { train: "Train", validation: "Validation", test: "Test" },
      bands: { Normal: "Normal", Elevated: "Elevated", High: "High", "Very High": "Very High" },
      quickPeriodLabels: {
        train_haze_2019: "2019 Haze Episode (Train)",
        train_2022_oct: "2022 Oct (Train)",
        val_2023_nov: "2023 Nov (Validation)",
        test_2024_oct: "2024 Oct (Test)",
        test_2024_end: "Latest 72h in Dataset (Test)",
      },
      presetLabels: {
        typical_clear: "Typical Clear Day",
        elevated_haze: "Elevated Regional Haze",
        rainy_monsoon: "Rainy Monsoon",
        calm_night: "Calm Humid Night",
      },
      datasetSpanDefault:
        "Supports the full 2017–2024 dataset (not limited to the test split) in Singapore Time (SGT, UTC+8).",
      datasetSpan: (first, last, total) =>
        `Supports all ${total} hourly origins from ${first} to ${last} SGT (spanning Train, Validation, and Test — not limited to the test set).`,
      footerMeta: (name, n) => `Model: ${name} (${n} training origins)`,
      rangeTitle: (s, e, h, trunc, maxO) =>
        `${s} to ${e} · +${h}h Forecast vs Actual${trunc ? ` (first ${maxO} origins shown)` : ""}`,
      focusTitle: (origin) => `Origin ${origin} SGT · 24h History → 6h Forecast`,
      focusSub: (splitHtml, cur) =>
        `Split: ${splitHtml} · Current East PM2.5: <strong>${cur} µg/m³</strong>`,
      focusContext: (r, w, fmt, wind) =>
        `<span><strong>5-Region Current PM2.5:</strong> E ${r.east} · N ${r.north} · S ${r.south} · W ${r.west} · C ${r.central} µg/m³</span>` +
        `<span><strong>Latest Weather:</strong> Temp ${fmt(w.temperature_c, "°C")} · RH ${fmt(w.humidity_pct, "%")} · Wind ${wind} · Rain ${fmt(w.rainfall_mm, "mm")}</span>`,
      customTitle: (origin, hrs) => `Custom Forecast · Origin ${origin} SGT → Next ${hrs}h`,
      modeDirect: "Direct",
      modeRoll: "Roll-forward",
      chartForecastTag: "Forecast →",
      noData: "No data",
      ttRange: (d, h, signedErr) =>
        `<strong>Target: ${d.target_time}</strong><br/>` +
        `Origin: ${d.origin} (${d.split})<br/>` +
        `Predicted (+${h}h): <b>${d.predicted.toFixed(1)}</b> µg/m³<br/>` +
        `Actual: <b>${d.actual.toFixed(1)}</b> µg/m³<br/>` +
        `Error: ${signedErr} µg/m³<br/>` +
        `<span style="opacity:.75">Click to inspect full 24h→6h trajectory</span>`,
      ttTrajPred: (v) => `Predicted: <b>${v}</b> µg/m³`,
      ttTrajActual: (v, signedErr) => `Actual: <b>${v}</b> µg/m³ (${signedErr})`,
      ttTrajDirect: "Mode: Direct 1–6h model",
      ttTrajRoll: "Mode: 6h roll-forward",
      errSeq24: "Custom 24h PM2.5 sequence must contain exactly 24 numbers between 0 and 500.",
      errInit: (msg) => `Initialization failed: ${msg}`,
      modelPillTitle: "Validation-selected best model",
      modelLoading: "Loading model...",
      modelLoadFailed: "Model unavailable",
      modelMetricPlaceholder: "Val MSE —",
      modelMetric: (mse, rmse) => `Val MSE ${mse} · RMSE ${rmse}`,
    },
    zh: {
      pageTitle: "新加坡东部 PM2.5 预测",
      appTitle: "新加坡东部 PM2.5 预测",
      appSubtitle: "Singapore East 1–6h Air Quality Forecasting",
      tabHistorical: "历史时段预测",
      tabHistoricalSub: "2017–2024（训练 / 验证 / 测试）",
      tabCustom: "任意时间 / 自定义情景",
      tabCustomSub: "数据集外 / 未来日期",
      histHeading: "选择预测时间段（训练集 / 验证集 / 测试集）",
      labelStart: "开始时间 (SGT)",
      labelEnd: "结束时间 (SGT)",
      labelHorizon: "曲线显示步长",
      btnRunRange: "开始预测",
      metricOrigins: "预测时刻数",
      metricMse: "6h 综合 MSE",
      metricRmse: "6h 综合 RMSE",
      metricMae: "6h 综合 MAE",
      rangeChartDefault: "选定时间段预测对比",
      rangeChartHint: "点击图中任意时刻，可在下方查看该时刻的 24 小时历史输入与未来 1–6 小时完整预测曲线。",
      legendActual: "实际值",
      legendPred: "模型预测",
      emptyRange: "请选择时间段并点击“开始预测”。",
      focusDefaultTitle: "单点 24h 历史 → 6h 预测轨迹",
      focusDefaultSub: "从上方时间段图表中选择任意时刻即可更新。",
      legendHist24: "过去 24h 观测",
      legendFutureActual: "未来 6h 实际",
      legendFuturePred: "未来 6h 预测",
      colStep: "步长",
      colTime: "时间 (SGT)",
      colPred: "预测",
      colActual: "实际",
      colError: "误差",
      colBand: "等级",
      customHeading: "任意时间与自定义输入预测（数据集外）",
      customHint: "可选择任意日期与时间（如今天、未来日期或自定义情景），日历周期特征由所选时间实时计算，并调用同一最优模型预测。",
      labelOrigin: "预测起点时间 (SGT)",
      labelWindow: "预测时长",
      labelEastCurrent: "当前东部 PM2.5 (µg/m³)",
      labelEastTrend: "过去 24h 变化趋势 (µg/m³)",
      labelRegOffset: "其他四区相对差值 (µg/m³)",
      labelTemp: "气温 (°C)",
      labelHumidity: "相对湿度 (%)",
      labelWindSpeed: "风速 (m/s)",
      labelWindDir: "风向 (°)",
      labelRain: "小时降雨量 (mm)",
      advSummary: "高级选项：手动输入过去 24 小时东部 PM2.5 序列（可选）",
      advLabel: "24 个逗号分隔的数值（从 t-23h 到 t0，留空则按上方当前值与趋势自动生成）",
      advPlaceholder: "例如: 12, 13, 13, 14, ...（共 24 个数字）",
      btnRunCustom: "生成未来预测",
      customChartDefault: "自定义时间预测结果",
      customChartHint: "青色实线为模型 1–6h 直接预测；若选择超过 6 小时，紫色虚线部分为保持所设气象条件不变的 6h 滚动外推结果。",
      legendInput24: "输入 24h 历史",
      legendDirect: "直接预测 (+1–6h)",
      legendRoll: "滚动外推 (>6h)",
      emptyCustom: "设置时间与气象条件后点击“生成未来预测”。",
      colForecastTime: "预测时间 (SGT)",
      colPm25: "PM2.5 (µg/m³)",
      colMethod: "方式",
      footerLeft: "新加坡空气质量预测 · 东部 PM2.5（1–6h 直接预测模型）",
      horizonOptions: ["+1h（1小时后）", "+2h（2小时后）", "+3h（3小时后）", "+4h（4小时后）", "+5h（5小时后）", "+6h（6小时后）"],
      windowOptions: {
        6: "未来 6 小时（模型直接输出）",
        12: "未来 12 小时（6h 直接 + 滚动外推）",
        18: "未来 18 小时（6h 直接 + 滚动外推）",
        24: "未来 24 小时（6h 直接 + 滚动外推）",
      },
      splits: { train: "训练集", validation: "验证集", test: "测试集" },
      bands: { Normal: "正常", Elevated: "偏高", High: "高", "Very High": "极高" },
      quickPeriodLabels: {
        train_haze_2019: "2019 雾霾时段（训练集）",
        train_2022_oct: "2022年10月（训练集）",
        val_2023_nov: "2023年11月（验证集）",
        test_2024_oct: "2024年10月（测试集）",
        test_2024_end: "数据集最后 72h（测试集）",
      },
      presetLabels: {
        typical_clear: "晴朗常态",
        elevated_haze: "区域雾霾升高",
        rainy_monsoon: "季风降雨",
        calm_night: "静风高湿夜间",
      },
      datasetSpanDefault:
        "支持 2017–2024 完整数据集（涵盖训练集 / 验证集 / 测试集，不限于测试集），时区为新加坡时间 (SGT, UTC+8)。",
      datasetSpan: (first, last, total) =>
        `支持 ${first} 至 ${last} 全部 ${total} 个小时（涵盖训练集 / 验证集 / 测试集，不限于测试集）。`,
      footerMeta: (name, n) => `模型: ${name}（${n} 条训练样本）`,
      rangeTitle: (s, e, h, trunc, maxO) =>
        `${s} 至 ${e} · +${h}h 预测对比${trunc ? `（已截取前 ${maxO} 个时刻）` : ""}`,
      focusTitle: (origin) => `起报时刻 ${origin} SGT · 24h 历史 → 6h 预测`,
      focusSub: (splitHtml, cur) =>
        `数据来源: ${splitHtml} · 当前东部 PM2.5: <strong>${cur} µg/m³</strong>`,
      focusContext: (r, w, fmt, wind) =>
        `<span><strong>五区当前 PM2.5:</strong> 东 ${r.east} · 北 ${r.north} · 南 ${r.south} · 西 ${r.west} · 中 ${r.central} µg/m³</span>` +
        `<span><strong>最新气象:</strong> 气温 ${fmt(w.temperature_c, "°C")} · 湿度 ${fmt(w.humidity_pct, "%")} · 风速 ${wind} · 降雨 ${fmt(w.rainfall_mm, "mm")}</span>`,
      customTitle: (origin, hrs) => `自定义预测 · 起点 ${origin} SGT → 未来 ${hrs} 小时`,
      modeDirect: "直接输出",
      modeRoll: "滚动外推",
      chartForecastTag: "预测 →",
      noData: "无数据",
      ttRange: (d, h, signedErr) =>
        `<strong>目标时间: ${d.target_time}</strong><br/>` +
        `起报时刻: ${d.origin} (${d.split})<br/>` +
        `预测 (+${h}h): <b>${d.predicted.toFixed(1)}</b> µg/m³<br/>` +
        `实际值: <b>${d.actual.toFixed(1)}</b> µg/m³<br/>` +
        `误差: ${signedErr} µg/m³<br/>` +
        `<span style="opacity:.75">点击查看完整 24h→6h 轨迹</span>`,
      ttTrajPred: (v) => `预测: <b>${v}</b> µg/m³`,
      ttTrajActual: (v, signedErr) => `实际: <b>${v}</b> µg/m³ (${signedErr})`,
      ttTrajDirect: "方式: 模型直接输出",
      ttTrajRoll: "方式: 6h 滚动外推",
      errSeq24: "自定义 24 小时 PM2.5 序列必须是恰好 24 个 0 到 500 之间的数字。",
      errInit: (msg) => `初始化失败: ${msg}`,
      modelPillTitle: "验证集选出的最优模型",
      modelLoading: "模型加载中...",
      modelLoadFailed: "模型加载失败",
      modelMetricPlaceholder: "验证集 MSE —",
      modelMetric: (mse, rmse) => `验证集 MSE ${mse} · RMSE ${rmse}`,
    },
  };

  const state = {
    lang: "en",
    meta: null,
    initFailed: false,
    mode: "historical",
    rangeData: null,
    focusDetail: null,
    customData: null,
    customLoaded: false,
    selectedOrigin: null,
    reqSeq: { range: 0, origin: 0, custom: 0 },
  };

  const $ = (id) => document.getElementById(id);
  const t = () => I18N[state.lang];
  const tooltip = $("chartTooltip");

  function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    }[ch]));
  }

  function showError(msg) {
    const el = $("errorBanner");
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    el.textContent = msg;
    el.classList.remove("hidden");
  }

  function formatShortTime(isoHour) {
    if (!isoHour) return "";
    const parts = isoHour.split("T");
    if (parts.length !== 2) return isoHour;
    return `${parts[0].slice(5)} ${parts[1].slice(0, 2)}:00`;
  }

  function formatFullTime(isoHour) {
    if (!isoHour) return "";
    const parts = isoHour.split("T");
    if (parts.length !== 2) return isoHour;
    return `${parts[0]} ${parts[1].slice(0, 2)}:00`;
  }

  function formatSignedError(err) {
    const rounded = Math.abs(err) < 0.05 ? 0 : err;
    return `${rounded >= 0 ? "+" : ""}${rounded.toFixed(1)}`;
  }

  function bandBadge(band) {
    const safeBand = String(band || "");
    const cls = safeBand.startsWith("Very")
      ? "band-Very"
      : `band-${safeBand.replace(/[^A-Za-z0-9_-]/g, "")}`;
    const label = escapeHtml(t().bands[safeBand] || safeBand);
    return `<span class="band-badge ${cls}">${label}</span>`;
  }

  function splitTagHtml(split, suffix = "") {
    const safeClass = String(split || "").replace(/[^A-Za-z0-9_-]/g, "");
    return `<span class="split-tag split-${safeClass}">${escapeHtml(splitLabel(split))}${escapeHtml(suffix)}</span>`;
  }

  function splitLabel(split) {
    return t().splits[split] || split;
  }

  function showTooltip(evt, html) {
    tooltip.innerHTML = html;
    tooltip.classList.remove("hidden");
    const pad = 14;
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    const rect = tooltip.getBoundingClientRect();
    if (x + rect.width > window.innerWidth - 10) x = evt.clientX - rect.width - pad;
    if (y + rect.height > window.innerHeight - 10) y = evt.clientY - rect.height - pad;
    x = Math.max(10, x);
    y = Math.max(10, y);
    tooltip.style.left = `${x}px`;
    tooltip.style.top = `${y}px`;
  }

  function hideTooltip() {
    tooltip.classList.add("hidden");
  }

  async function parseJsonResponse(res) {
    const text = await res.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      throw new Error("Invalid JSON response from server.");
    }
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  async function apiGet(url) {
    const res = await fetch(url);
    return parseJsonResponse(res);
  }

  async function apiPost(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    return parseJsonResponse(res);
  }

  function parseIsoHourMs(isoHour) {
    const [datePart, hourPart] = isoHour.split("T");
    const [y, m, d] = datePart.split("-").map(Number);
    const h = Number(hourPart.slice(0, 2));
    return Date.UTC(y, m - 1, d, h);
  }

  function addHoursIso(isoHour, hours) {
    // isoHour: "YYYY-MM-DDTHH" treated as wall-clock UTC+8 without local TZ drift
    const dt = new Date(parseIsoHourMs(isoHour) + hours * 3600000);
    const pad2 = (n) => String(n).padStart(2, "0");
    return `${dt.getUTCFullYear()}-${pad2(dt.getUTCMonth() + 1)}-${pad2(dt.getUTCDate())}T${pad2(dt.getUTCHours())}`;
  }

  function buildPath(points) {
    if (!points.length) return "";
    return points
      .map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`)
      .join(" ");
  }

  function buildSegmentedPath(points, timestampsMs, maxStepMs = 3600000) {
    if (!points.length) return "";
    return points
      .map((p, i) => {
        const breakLine = i === 0 || timestampsMs[i] - timestampsMs[i - 1] > maxStepMs;
        return `${breakLine ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`;
      })
      .join(" ");
  }

  function applyHorizonToRangeData(data, horizon) {
    const hIdx = horizon - 1;
    data.horizon = horizon;
    data.series.forEach((pt) => {
      pt.predicted = pt.all_predicted[hIdx];
      pt.actual = pt.all_actual[hIdx];
      pt.target_time = addHoursIso(pt.origin, horizon);
    });
  }

  function niceBounds(values) {
    const finite = values.filter((v) => Number.isFinite(v));
    if (!finite.length) return [0, 50];
    let minV = Math.min(...finite);
    let maxV = Math.max(...finite);
    if (maxV - minV < 6) {
      minV = Math.max(0, minV - 3);
      maxV = maxV + 3;
    } else {
      const pad = (maxV - minV) * 0.12;
      minV = Math.max(0, minV - pad);
      maxV = maxV + pad;
    }
    return [Math.floor(minV), Math.ceil(maxV)];
  }

  function renderQuickAndScenarioButtons() {
    if (!state.meta) return;
    const dict = t();

    const quickEl = $("quickPeriods");
    quickEl.innerHTML = "";
    state.meta.quick_periods.forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-chip";
      btn.textContent = dict.quickPeriodLabels[p.id] || p.label;
      btn.addEventListener("click", () => {
        $("rangeStart").value = p.start;
        $("rangeEnd").value = p.end;
        runHistoricalRange();
      });
      quickEl.appendChild(btn);
    });

    const scenEl = $("scenarioPresets");
    scenEl.innerHTML = "";
    Object.entries(state.meta.presets).forEach(([key, preset]) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-chip";
      btn.textContent = dict.presetLabels[key] || preset.label;
      btn.addEventListener("click", () => {
        applyScenarioPreset(key);
        runCustomForecast();
      });
      scenEl.appendChild(btn);
    });
  }

  function applyLanguage() {
    const dict = t();
    document.documentElement.lang = state.lang === "zh" ? "zh-CN" : "en";
    document.title = dict.pageTitle;

    document.querySelectorAll("#langToggle .lang-opt").forEach((el) => {
      el.classList.toggle("active", el.dataset.lang === state.lang);
    });

    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.dataset.i18n;
      if (dict[key] !== undefined) {
        el.textContent = dict[key];
      }
    });

    $("cHistorySeq").placeholder = dict.advPlaceholder;

    const horizonSel = $("rangeHorizon");
    Array.from(horizonSel.options).forEach((opt, idx) => {
      if (dict.horizonOptions[idx]) opt.textContent = dict.horizonOptions[idx];
    });

    const windowSel = $("customHours");
    Array.from(windowSel.options).forEach((opt) => {
      const label = dict.windowOptions[Number(opt.value)];
      if (label) opt.textContent = label;
    });

    if (state.meta) {
      $("modelPill").classList.remove("is-error");
      $("modelPill").title = dict.modelPillTitle;
      $("modelMetricLabel").textContent = dict.modelMetric(
        state.meta.validation_mse.toFixed(2),
        state.meta.validation_rmse.toFixed(2)
      );
      $("datasetSpanHint").textContent = dict.datasetSpan(
        formatFullTime(state.meta.dataset_range.first),
        formatFullTime(state.meta.dataset_range.last),
        state.meta.dataset_range.total_origins.toLocaleString()
      );
      $("footerMeta").textContent = dict.footerMeta(
        state.meta.model_name,
        state.meta.training_origins.toLocaleString()
      );
      renderQuickAndScenarioButtons();
    } else {
      $("modelPill").classList.toggle("is-error", state.initFailed);
      $("modelPill").title = dict.modelPillTitle;
      $("modelNameLabel").textContent = state.initFailed ? dict.modelLoadFailed : dict.modelLoading;
      $("modelMetricLabel").textContent = dict.modelMetricPlaceholder;
      $("datasetSpanHint").textContent = dict.datasetSpanDefault;
    }

    if (state.rangeData) {
      renderRangeSummaryAndChart(state.rangeData);
    }
    if (state.focusDetail) {
      renderFocusDetail(state.focusDetail, { updateRangeChart: false });
    }
    if (state.customData) {
      renderCustomResult(state.customData);
    }
  }

  function renderRangeChart(data, { restoreFocus = false } = {}) {
    hideTooltip();
    const wrap = $("rangeChartWrap");
    const series = data.series;
    if (!series.length) {
      wrap.innerHTML = `<div class="empty-state">${t().noData}</div>`;
      return;
    }

    const W = 960;
    const H = 310;
    const pad = { top: 20, right: 38, bottom: 44, left: 52 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const allVals = series.flatMap((d) => [d.actual, d.predicted]);
    const [yMin, yMax] = niceBounds(allVals);
    const timesMs = series.map((d) => parseIsoHourMs(d.target_time));
    const minT = timesMs[0];
    const maxT = timesMs[timesMs.length - 1];
    const spanT = maxT - minT;
    const xScale = (i) =>
      spanT <= 0 ? pad.left + plotW / 2 : pad.left + ((timesMs[i] - minT) / spanT) * plotW;
    const yScale = (v) => pad.top + ((yMax - v) / (yMax - yMin || 1)) * plotH;

    const yTicks = 5;
    let gridSvg = "";
    for (let i = 0; i <= yTicks; i++) {
      const val = yMin + ((yMax - yMin) * i) / yTicks;
      const y = yScale(val);
      gridSvg += `
        <line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-dasharray="3,3" />
        <text x="${pad.left - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#64748b">${val.toFixed(0)}</text>
      `;
    }

    const xTickCount = Math.min(7, series.length);
    const candidateTickIndices = [];
    if (xTickCount === 1 || spanT <= 0) {
      candidateTickIndices.push(0);
    } else {
      for (let i = 0; i < xTickCount; i++) {
        const targetT = minT + (spanT * i) / (xTickCount - 1);
        let bestIdx = 0;
        let bestDist = Infinity;
        for (let j = 0; j < timesMs.length; j++) {
          const dist = Math.abs(timesMs[j] - targetT);
          if (dist < bestDist) {
            bestDist = dist;
            bestIdx = j;
          }
        }
        if (!candidateTickIndices.includes(bestIdx)) candidateTickIndices.push(bestIdx);
      }
    }
    const minTickGapPx = 88;
    const xTickIndices = [];
    for (const idx of candidateTickIndices) {
      const px = xScale(idx);
      if (!xTickIndices.length || px - xScale(xTickIndices[xTickIndices.length - 1]) >= minTickGapPx) {
        xTickIndices.push(idx);
      }
    }
    const lastIdx = series.length - 1;
    if (
      xTickIndices.length &&
      xTickIndices[xTickIndices.length - 1] !== lastIdx &&
      xScale(lastIdx) - xScale(xTickIndices[xTickIndices.length - 1]) >= minTickGapPx
    ) {
      xTickIndices.push(lastIdx);
    }
    const xTicksSvg = xTickIndices
      .map(
        (idx) => `
        <text x="${xScale(idx).toFixed(1)}" y="${H - 14}" text-anchor="middle" font-size="11" fill="#64748b">
          ${escapeHtml(formatShortTime(series[idx].target_time))}
        </text>
      `
      )
      .join("");

    const actualPts = series.map((d, i) => [xScale(i), yScale(d.actual)]);
    const predPts = series.map((d, i) => [xScale(i), yScale(d.predicted)]);

    // Render dots for short ranges or isolated points flanked by missing-hour gaps
    const hourMs = 3600000;
    const dotIndices =
      series.length <= 24
        ? series.map((_, i) => i)
        : series
            .map((_, i) => i)
            .filter(
              (i) =>
                (i === 0 || timesMs[i] - timesMs[i - 1] > hourMs) &&
                (i === series.length - 1 || timesMs[i + 1] - timesMs[i] > hourMs)
            );
    const pointDots = dotIndices
      .map(
        (i) =>
          `<circle cx="${xScale(i).toFixed(1)}" cy="${yScale(series[i].actual).toFixed(1)}" r="3.4" fill="#0f172a" stroke="#fff" stroke-width="1.2" />` +
          `<circle cx="${xScale(i).toFixed(1)}" cy="${yScale(series[i].predicted).toFixed(1)}" r="3.6" fill="#0d9488" stroke="#fff" stroke-width="1.2" />`
      )
      .join("");

    const focusIdx = series.findIndex((d) => d.origin === state.selectedOrigin);
    let focusMarker = "";
    if (focusIdx >= 0) {
      const fx = xScale(focusIdx);
      focusMarker = `
        <line x1="${fx.toFixed(1)}" y1="${pad.top}" x2="${fx.toFixed(1)}" y2="${H - pad.bottom}" stroke="#2563eb" stroke-width="1.5" stroke-dasharray="4,3" />
        <circle cx="${fx.toFixed(1)}" cy="${yScale(series[focusIdx].predicted).toFixed(1)}" r="5.5" fill="#0d9488" stroke="#fff" stroke-width="2" />
        <circle cx="${fx.toFixed(1)}" cy="${yScale(series[focusIdx].actual).toFixed(1)}" r="5" fill="#0f172a" stroke="#fff" stroke-width="2" />
      `;
    }

    const activeTabIdx = focusIdx >= 0 ? focusIdx : series.length - 1;
    const hitRects = series
      .map((d, i) => {
        const cx = xScale(i);
        const left = i === 0 ? Math.max(pad.left, cx - 20) : (xScale(i - 1) + cx) / 2;
        const right =
          i === series.length - 1 ? Math.min(W - pad.right, cx + 20) : (cx + xScale(i + 1)) / 2;
        const width = Math.max(1, right - left);
        const label = escapeHtml(`${formatFullTime(d.origin)} (+${data.horizon}h: ${d.predicted.toFixed(1)} vs ${d.actual.toFixed(1)})`);
        const tabIdx = i === activeTabIdx ? "0" : "-1";
        return `<rect class="hit-bar" data-idx="${i}" tabindex="${tabIdx}" role="button" aria-label="${label}" x="${left.toFixed(1)}" y="${pad.top}" width="${width.toFixed(1)}" height="${plotH}" fill="transparent" style="cursor:pointer" />`;
      })
      .join("");

    wrap.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Predicted vs actual PM2.5 chart">
        ${gridSvg}
        ${xTicksSvg}
        <text x="14" y="${pad.top + plotH / 2}" transform="rotate(-90 14 ${pad.top + plotH / 2})" text-anchor="middle" font-size="11" fill="#64748b">PM2.5 (µg/m³)</text>
        <path d="${buildSegmentedPath(actualPts, timesMs)}" fill="none" stroke="#0f172a" stroke-width="2" />
        <path d="${buildSegmentedPath(predPts, timesMs)}" fill="none" stroke="#0d9488" stroke-width="2.2" />
        ${pointDots}
        ${focusMarker}
        ${hitRects}
      </svg>
    `;

    const svgEl = wrap.querySelector("svg");
    svgEl.addEventListener("mousemove", (evt) => {
      const bar = evt.target.closest(".hit-bar");
      if (!bar) {
        hideTooltip();
        return;
      }
      const d = series[Number(bar.dataset.idx)];
      const err = d.predicted - d.actual;
      showTooltip(
        evt,
        t().ttRange(
          {
            ...d,
            origin: escapeHtml(formatFullTime(d.origin)),
            target_time: escapeHtml(formatFullTime(d.target_time)),
            split: escapeHtml(splitLabel(d.split)),
          },
          data.horizon,
          formatSignedError(err)
        )
      );
    });
    svgEl.addEventListener("mouseleave", hideTooltip);
    svgEl.addEventListener("click", (evt) => {
      const bar = evt.target.closest(".hit-bar");
      if (!bar) return;
      const d = series[Number(bar.dataset.idx)];
      inspectOrigin(d.origin);
    });
    svgEl.addEventListener("keydown", (evt) => {
      const bar = evt.target.closest(".hit-bar");
      if (!bar) return;
      const idx = Number(bar.dataset.idx);
      let nextIdx = null;
      if (evt.key === "ArrowLeft") nextIdx = Math.max(0, idx - 1);
      else if (evt.key === "ArrowRight") nextIdx = Math.min(series.length - 1, idx + 1);
      else if (evt.key === "Home") nextIdx = 0;
      else if (evt.key === "End") nextIdx = series.length - 1;

      if (nextIdx !== null) {
        evt.preventDefault();
        if (nextIdx !== idx) {
          const nextBar = svgEl.querySelector(`.hit-bar[data-idx="${nextIdx}"]`);
          if (nextBar) {
            bar.setAttribute("tabindex", "-1");
            nextBar.setAttribute("tabindex", "0");
            nextBar.focus({ preventScroll: true });
          }
        }
        return;
      }
      if (evt.key !== "Enter" && evt.key !== " ") return;
      evt.preventDefault();
      const d = series[idx];
      inspectOrigin(d.origin, { restoreFocus: true });
    });

    if (restoreFocus && focusIdx >= 0) {
      const focusedBar = svgEl.querySelector(`.hit-bar[data-idx="${focusIdx}"]`);
      if (focusedBar) focusedBar.focus({ preventScroll: true });
    }
  }

  function renderRangeSummaryAndChart(data) {
    const hIdx = data.horizon - 1;
    $("mCount").textContent = `${data.count}${data.truncated ? "+" : ""}`;
    $("mSplits").innerHTML = Object.entries(data.split_counts)
      .map(([sp, cnt]) => splitTagHtml(sp, `: ${cnt}`))
      .join("");
    $("mMse").textContent = data.metrics.mse.toFixed(2);
    const hMse = data.metrics.per_horizon_mse?.[hIdx];
    $("mMseNote").textContent =
      hMse !== undefined ? `(µg/m³)² · +${data.horizon}h: ${hMse.toFixed(2)}` : "(µg/m³)²";
    $("mRmse").textContent = data.metrics.rmse.toFixed(2);
    $("mRmseNote").textContent =
      hMse !== undefined ? `µg/m³ · +${data.horizon}h: ${Math.sqrt(hMse).toFixed(2)}` : "µg/m³";
    $("mMae").textContent = data.metrics.mae.toFixed(2);
    const hMae = data.metrics.per_horizon_mae?.[hIdx];
    $("mMaeNote").textContent =
      hMae !== undefined ? `µg/m³ · +${data.horizon}h: ${hMae.toFixed(2)}` : "µg/m³";
    $("rangeChartTitle").textContent = t().rangeTitle(
      formatFullTime(data.requested_start),
      formatFullTime(data.requested_end),
      data.horizon,
      data.truncated,
      data.max_origins
    );
    renderRangeChart(data);
  }

  function renderTrajectoryChart(wrapEl, opts) {
    hideTooltip();
    const { historyTimes, historyEast, targetTimes, predicted, actual, stepTypes } = opts;
    const totalLen = historyEast.length + predicted.length;
    const W = 680;
    const H = 290;
    const pad = { top: 20, right: 38, bottom: 44, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const allVals = [...historyEast, ...predicted, ...(actual || [])];
    const [yMin, yMax] = niceBounds(allVals);
    const xScale = (i) => pad.left + (i / Math.max(1, totalLen - 1)) * plotW;
    const yScale = (v) => pad.top + ((yMax - v) / (yMax - yMin || 1)) * plotH;

    let gridSvg = "";
    for (let i = 0; i <= 5; i++) {
      const val = yMin + ((yMax - yMin) * i) / 5;
      const y = yScale(val);
      gridSvg += `
        <line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-dasharray="3,3" />
        <text x="${pad.left - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#64748b">${val.toFixed(0)}</text>
      `;
    }

    const originIdx = historyEast.length - 1;
    const originX = xScale(originIdx);

    const allTimes = [...historyTimes, ...targetTimes];
    const tickIndices = [0, 8, 16, originIdx];
    for (let step = 6; step < predicted.length; step += 6) {
      tickIndices.push(originIdx + step);
    }
    tickIndices.push(totalLen - 1);
    const candidateTicks = [...new Set(tickIndices.filter((i) => i >= 0 && i < totalLen))].sort(
      (a, b) => a - b
    );
    const minTickGapPx = 80;
    const uniqueTicks = [];
    for (const idx of candidateTicks) {
      const px = xScale(idx);
      if (!uniqueTicks.length || px - xScale(uniqueTicks[uniqueTicks.length - 1]) >= minTickGapPx) {
        uniqueTicks.push(idx);
      } else if (idx === originIdx && uniqueTicks.length > 1) {
        uniqueTicks[uniqueTicks.length - 1] = idx;
      }
    }
    const lastIdx = totalLen - 1;
    if (
      uniqueTicks.length &&
      uniqueTicks[uniqueTicks.length - 1] !== lastIdx &&
      xScale(lastIdx) - xScale(uniqueTicks[uniqueTicks.length - 1]) >= minTickGapPx
    ) {
      uniqueTicks.push(lastIdx);
    }
    const xTicksSvg = uniqueTicks
      .map(
        (idx) =>
          `<text x="${xScale(idx).toFixed(1)}" y="${H - 14}" text-anchor="middle" font-size="10.5" fill="#64748b">${escapeHtml(formatShortTime(allTimes[idx]))}</text>`
      )
      .join("");

    const histPts = historyEast.map((v, i) => [xScale(i), yScale(v)]);
    const anchor = [xScale(originIdx), yScale(historyEast[originIdx])];

    const directCount = stepTypes
      ? stepTypes.filter((st) => st === "direct").length
      : predicted.length;
    const directPts = [
      anchor,
      ...predicted.slice(0, directCount).map((v, i) => [xScale(originIdx + 1 + i), yScale(v)]),
    ];
    let rollSvg = "";
    if (directCount < predicted.length) {
      const rollAnchor = directPts[directPts.length - 1];
      const rollPts = [
        rollAnchor,
        ...predicted.slice(directCount).map((v, i) => [xScale(originIdx + 1 + directCount + i), yScale(v)]),
      ];
      rollSvg = `<path d="${buildPath(rollPts)}" fill="none" stroke="#7c3aed" stroke-width="2.3" stroke-dasharray="6,4" />`;
    }

    let actualSvg = "";
    if (actual && actual.length) {
      const actPts = [anchor, ...actual.map((v, i) => [xScale(originIdx + 1 + i), yScale(v)])];
      actualSvg = `<path d="${buildPath(actPts)}" fill="none" stroke="#0f172a" stroke-width="2" />`;
    }

    const predDots = predicted
      .map((v, i) => {
        const isRoll = stepTypes && stepTypes[i] !== "direct";
        const color = isRoll ? "#7c3aed" : "#0d9488";
        return `<circle class="traj-dot" data-h="${i}" cx="${xScale(originIdx + 1 + i).toFixed(1)}" cy="${yScale(v).toFixed(1)}" r="4.2" fill="${color}" stroke="#fff" stroke-width="1.5" style="cursor:pointer" />`;
      })
      .join("");

    const actualDots = actual
      ? actual
          .map(
            (v, i) =>
              `<circle cx="${xScale(originIdx + 1 + i).toFixed(1)}" cy="${yScale(v).toFixed(1)}" r="3.4" fill="#0f172a" stroke="#fff" stroke-width="1.2" />`
          )
          .join("")
      : "";

    wrapEl.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="24h history and future forecast trajectory">
        <rect x="${originX.toFixed(1)}" y="${pad.top}" width="${(W - pad.right - originX).toFixed(1)}" height="${plotH}" fill="rgba(13, 148, 136, 0.05)" />
        ${gridSvg}
        ${xTicksSvg}
        <line x1="${originX.toFixed(1)}" y1="${pad.top}" x2="${originX.toFixed(1)}" y2="${H - pad.bottom}" stroke="#94a3b8" stroke-dasharray="4,3" />
        <text x="${(originX + 4).toFixed(1)}" y="${pad.top + 12}" font-size="10.5" fill="#0f766e" font-weight="600">${t().chartForecastTag}</text>
        <path d="${buildPath(histPts)}" fill="none" stroke="#64748b" stroke-width="2" />
        ${actualSvg}
        <path d="${buildPath(directPts)}" fill="none" stroke="#0d9488" stroke-width="2.5" />
        ${rollSvg}
        ${actualDots}
        ${predDots}
      </svg>
    `;

    wrapEl.querySelectorAll(".traj-dot").forEach((dot) => {
      dot.addEventListener("mousemove", (evt) => {
        const i = Number(dot.dataset.h);
        const dict = t();
        const lines = [
          `<strong>+${i + 1}h · ${escapeHtml(formatFullTime(targetTimes[i]))}</strong>`,
          dict.ttTrajPred(predicted[i].toFixed(1)),
        ];
        if (actual && actual[i] !== undefined) {
          const err = predicted[i] - actual[i];
          lines.push(dict.ttTrajActual(actual[i].toFixed(1), formatSignedError(err)));
        }
        if (stepTypes) {
          lines.push(stepTypes[i] === "direct" ? dict.ttTrajDirect : dict.ttTrajRoll);
        }
        showTooltip(evt, lines.join("<br/>"));
      });
      dot.addEventListener("mouseleave", hideTooltip);
    });
  }

  function renderFocusDetail(detail, { updateRangeChart = true, restoreFocus = false } = {}) {
    state.focusDetail = detail;
    state.selectedOrigin = detail.origin;
    const dict = t();

    $("focusTitle").textContent = dict.focusTitle(formatFullTime(detail.origin));
    $("focusSubtitle").innerHTML = dict.focusSub(
      splitTagHtml(detail.split),
      detail.current_east.toFixed(1)
    );

    renderTrajectoryChart($("focusChartWrap"), {
      historyTimes: detail.history_times,
      historyEast: detail.history_east,
      targetTimes: detail.target_times,
      predicted: detail.predicted,
      actual: detail.actual,
    });

    const fmtVal = (v, unit) => (v === null || v === undefined ? "N/A" : escapeHtml(`${v}${unit}`));
    const windStr =
      Number.isFinite(detail.weather.wind_u_ms) && Number.isFinite(detail.weather.wind_v_ms)
        ? escapeHtml(`${Math.hypot(detail.weather.wind_u_ms, detail.weather.wind_v_ms).toFixed(1)} m/s`)
        : "N/A";
    const safeRegional = {
      east: escapeHtml(detail.regional_current.east),
      north: escapeHtml(detail.regional_current.north),
      south: escapeHtml(detail.regional_current.south),
      west: escapeHtml(detail.regional_current.west),
      central: escapeHtml(detail.regional_current.central),
    };
    $("focusContext").innerHTML = dict.focusContext(safeRegional, detail.weather, fmtVal, windStr);

    const tbody = $("focusTable").querySelector("tbody");
    tbody.innerHTML = detail.predicted
      .map((p, i) => {
        const a = detail.actual[i];
        const err = p - a;
        return `
          <tr>
            <td><strong>+${i + 1}h</strong></td>
            <td>${escapeHtml(formatShortTime(detail.target_times[i]))}</td>
            <td><strong>${p.toFixed(1)}</strong></td>
            <td>${a.toFixed(1)}</td>
            <td>${formatSignedError(err)}</td>
            <td>${bandBadge(detail.bands[i])}</td>
          </tr>
        `;
      })
      .join("");

    if (updateRangeChart && state.rangeData) {
      renderRangeChart(state.rangeData, { restoreFocus });
    }
  }

  function renderCustomResult(data) {
    state.customData = data;
    const dict = t();
    $("customChartTitle").textContent = dict.customTitle(
      formatFullTime(data.origin),
      data.forecast_hours
    );

    renderTrajectoryChart($("customChartWrap"), {
      historyTimes: data.history_times,
      historyEast: data.history_east,
      targetTimes: data.target_times,
      predicted: data.predicted,
      stepTypes: data.step_types,
    });

    const tbody = $("customTable").querySelector("tbody");
    tbody.innerHTML = data.predicted
      .map((v, i) => {
        const isDirect = data.step_types[i] === "direct";
        return `
          <tr>
            <td><strong>+${i + 1}h</strong></td>
            <td>${escapeHtml(formatShortTime(data.target_times[i]))}</td>
            <td><strong>${v.toFixed(1)}</strong></td>
            <td>${escapeHtml(isDirect ? dict.modeDirect : dict.modeRoll)}</td>
            <td>${bandBadge(data.bands[i])}</td>
          </tr>
        `;
      })
      .join("");
  }

  async function inspectOrigin(originIso, { restoreFocus = false } = {}) {
    const seq = ++state.reqSeq.origin;
    try {
      showError("");
      const detail = await apiPost("/api/predict/origin", { origin: originIso });
      if (seq !== state.reqSeq.origin) return;
      renderFocusDetail(detail, { restoreFocus });
    } catch (err) {
      if (seq !== state.reqSeq.origin) return;
      if (state.mode === "historical") showError(err.message);
    }
  }

  async function runHistoricalRange(evt) {
    if (evt) evt.preventDefault();
    const seq = ++state.reqSeq.range;
    ++state.reqSeq.origin;
    const btn = $("runRangeBtn");
    btn.disabled = true;
    showError("");
    try {
      const data = await apiPost("/api/predict/range", {
        start: $("rangeStart").value,
        end: $("rangeEnd").value,
        horizon: Number($("rangeHorizon").value),
      });
      if (seq !== state.reqSeq.range) return;
      const currentHorizon = Number($("rangeHorizon").value);
      if (data.horizon !== currentHorizon) {
        applyHorizonToRangeData(data, currentHorizon);
      }
      state.rangeData = data;
      state.selectedOrigin = data.focus.origin;
      renderRangeSummaryAndChart(data);
      renderFocusDetail(data.focus, { updateRangeChart: false });
    } catch (err) {
      if (seq !== state.reqSeq.range) return;
      if (state.mode === "historical") showError(err.message);
    } finally {
      if (seq === state.reqSeq.range) {
        btn.disabled = false;
      }
    }
  }

  function syncCustomSeqRequired() {
    const hasSeq = $("cHistorySeq").value.trim().length > 0;
    $("cEastCurrent").required = !hasSeq;
    $("cEastTrend").required = !hasSeq;
    $("cEastCurrent").disabled = hasSeq;
    $("cEastTrend").disabled = hasSeq;
  }

  function applyScenarioPreset(key) {
    const preset = state.meta?.presets?.[key];
    if (!preset) return;
    $("cEastCurrent").value = preset.east_current;
    $("cEastTrend").value = preset.east_trend_24h;
    $("cRegionalOffset").value = preset.regional_offset;
    $("cTemp").value = preset.temperature_c;
    $("cHumidity").value = preset.humidity_pct;
    $("cWindSpeed").value = preset.wind_speed_ms;
    $("cWindDir").value = preset.wind_dir_deg;
    $("cRain").value = preset.rainfall_mm;
    $("cHistorySeq").value = "";
    syncCustomSeqRequired();
  }

  async function runCustomForecast(evt) {
    if (evt) {
      evt.preventDefault();
    } else if (!$("customForm").reportValidity()) {
      return;
    }
    const seq = ++state.reqSeq.custom;
    const btn = $("runCustomBtn");
    btn.disabled = true;
    showError("");
    try {
      const payload = {
        origin: $("customOrigin").value,
        forecast_hours: Number($("customHours").value),
        regional_offset: Number($("cRegionalOffset").value),
        temperature_c: Number($("cTemp").value),
        humidity_pct: Number($("cHumidity").value),
        wind_speed_ms: Number($("cWindSpeed").value),
        wind_dir_deg: Number($("cWindDir").value),
        rainfall_mm: Number($("cRain").value),
      };

      const rawSeq = $("cHistorySeq").value.trim();
      if (rawSeq) {
        const nums = rawSeq
          .split(/[\s,，]+/)
          .filter(Boolean)
          .map(Number);
        if (nums.length !== 24 || nums.some((n) => !Number.isFinite(n) || n < 0 || n > 500)) {
          throw new Error(t().errSeq24);
        }
        payload.east_history_24h = nums;
      } else {
        payload.east_current = Number($("cEastCurrent").value);
        payload.east_trend_24h = Number($("cEastTrend").value);
      }

      const data = await apiPost("/api/predict/custom", payload);
      if (seq !== state.reqSeq.custom) return;
      state.customLoaded = true;
      renderCustomResult(data);
    } catch (err) {
      if (seq !== state.reqSeq.custom) return;
      if (state.mode === "custom") showError(err.message);
    } finally {
      if (seq === state.reqSeq.custom) {
        btn.disabled = false;
      }
    }
  }

  function switchMode(mode) {
    hideTooltip();
    state.mode = mode;
    showError("");
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const active = btn.dataset.mode === mode;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    $("historicalPanel").classList.toggle("hidden", mode !== "historical");
    $("customPanel").classList.toggle("hidden", mode !== "custom");
    if (mode === "custom" && !state.customLoaded && state.meta) {
      runCustomForecast();
    }
  }

  function defaultNowSGT() {
    const sgt = new Date(Date.now() + 8 * 3600000);
    const pad2 = (n) => String(n).padStart(2, "0");
    return `${sgt.getUTCFullYear()}-${pad2(sgt.getUTCMonth() + 1)}-${pad2(sgt.getUTCDate())}T${pad2(sgt.getUTCHours())}:00`;
  }

  async function init() {
    $("langToggle").addEventListener("click", () => {
      state.lang = state.lang === "en" ? "zh" : "en";
      applyLanguage();
    });

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchMode(btn.dataset.mode));
    });
    $("rangeForm").addEventListener("submit", runHistoricalRange);
    $("rangeHorizon").addEventListener("change", () => {
      if (!state.rangeData) return;
      applyHorizonToRangeData(state.rangeData, Number($("rangeHorizon").value));
      renderRangeSummaryAndChart(state.rangeData);
    });
    $("cHistorySeq").addEventListener("input", syncCustomSeqRequired);
    $("customForm").addEventListener("submit", runCustomForecast);

    syncCustomSeqRequired();
    applyLanguage();

    try {
      const meta = await apiGet("/api/meta");
      state.meta = meta;

      $("modelNameLabel").textContent = meta.model_name;
      applyLanguage();

      if (meta.dataset_range?.first && meta.dataset_range?.last) {
        const minIso = `${meta.dataset_range.first}:00`;
        const maxIso = `${meta.dataset_range.last}:00`;
        $("rangeStart").min = minIso;
        $("rangeStart").max = maxIso;
        $("rangeEnd").min = minIso;
        $("rangeEnd").max = maxIso;
      }
      $("rangeStart").value = meta.default_range?.start || "2023-11-15T00:00";
      $("rangeEnd").value = meta.default_range?.end || "2023-11-18T00:00";
      $("customOrigin").value = defaultNowSGT();

      await runHistoricalRange();
    } catch (err) {
      state.initFailed = true;
      applyLanguage();
      showError(t().errInit(err.message));
    }
  }

  init();
})();
