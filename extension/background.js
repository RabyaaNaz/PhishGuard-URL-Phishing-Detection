const API = "http://127.0.0.1:5000/api/check";
const cache = new Map();

async function check(url) {
  if (cache.has(url)) {
    return cache.get(url);
  }
  try {
    const response = await fetch(API + "?mode=strict&url=" + encodeURIComponent(url));
    if (!response.ok) {
      throw new Error("bad response");
    }
    const data = await response.json();
    cache.set(url, data);
    return data;
  } catch (error) {
    return { verdict: "unavailable" };
  }
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (!message || message.type !== "check") {
    return false;
  }
  check(message.url).then((data) => {
    if (sender.tab && sender.tab.id !== undefined) {
      let text = "?";
      let color = "#6b7280";
      if (data.verdict === "phishing") {
        text = "!";
        color = "#dc2626";
      } else if (data.verdict === "legitimate") {
        text = "OK";
        color = "#16a34a";
      }
      chrome.action.setBadgeText({ tabId: sender.tab.id, text: text });
      chrome.action.setBadgeBackgroundColor({ tabId: sender.tab.id, color: color });
    }
    sendResponse(data);
  });
  return true;
});