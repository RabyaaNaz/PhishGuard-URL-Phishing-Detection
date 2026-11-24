(function () {
  if (window.top !== window) {
    return;
  }
  const host = location.hostname;
  if (host === "127.0.0.1" || host === "localhost") {
    return;
  }

  chrome.runtime.sendMessage({ type: "check", url: location.href }, (data) => {
    if (chrome.runtime.lastError || !data || data.verdict !== "phishing") {
      return;
    }

    const bar = document.createElement("div");
    bar.style.cssText =
      "position:fixed;top:0;left:0;right:0;z-index:2147483647;background:#b91c1c;color:#fff;" +
      "padding:14px 18px;font:600 16px/1.4 Arial,sans-serif;display:flex;gap:16px;" +
      "align-items:center;justify-content:space-between;box-shadow:0 2px 8px rgba(0,0,0,.4);";

    const text = document.createElement("div");
    text.textContent = "PhishGuard warning: this address looks like phishing. " +
      (data.reason || "") + " Do not enter passwords or personal information.";

    const buttons = document.createElement("div");
    buttons.style.cssText = "display:flex;gap:10px;flex-shrink:0;";

    const leave = document.createElement("button");
    leave.textContent = "Leave this page";
    leave.style.cssText = "padding:8px 14px;border:0;border-radius:6px;background:#fff;color:#b91c1c;font-weight:700;cursor:pointer;";
    leave.onclick = function () {
      if (history.length > 1) {
        history.back();
      } else {
        window.location.href = "about:blank";
      }
    };

    const dismiss = document.createElement("button");
    dismiss.textContent = "Dismiss";
    dismiss.style.cssText = "padding:8px 14px;border:1px solid #fff;border-radius:6px;background:transparent;color:#fff;font-weight:700;cursor:pointer;";
    dismiss.onclick = function () {
      bar.remove();
    };

    buttons.appendChild(leave);
    buttons.appendChild(dismiss);
    bar.appendChild(text);
    bar.appendChild(buttons);
    document.documentElement.appendChild(bar);
  });
})();