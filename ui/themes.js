let waveColor;
(() => {
  // Name, background, accent, highlight, heart hue rotation.
  const themes = [
    ["Midnight blue", "#050b24", "#22d3ee", "#2563eb", 31],
    ["Deep purple", "#100b25", "#c4b5fd", "#8b5cf6", 108],
    ["Navy & coral", "#080f24", "#ff6976", "#ff8fa3", 204],
    ["Arctic white", "#f5f9ff", "#1d55c9", "#67e8f9", -137],
    ["Indigo & pink", "#090920", "#f472b6", "#22d3ee", 167],
    ["Champagne Gold", "#121212", "#d4af37", "#f5deb3", -113]
  ];
  const body = document.body;
  const trigger = document.querySelector("#themes");
  const picker = document.querySelector("#palette");
  const key = "heartsense.palette";
  function choose(index) {
    const [,base,accent,light,hue] = themes[index];
    body.dataset.theme = index;
    for (const [key,value] of Object.entries({base,accent,light,hue:hue+"deg"}))
      body.style.setProperty("--"+key,value);
    waveColor = accent.slice(1).match(/../g).map(hex=>parseInt(hex,16)).join(",");
    [...picker.children].forEach((button,i)=>button.setAttribute("aria-pressed",i===index));
    trigger.title = themes[index][0] + " · Change theme";
    try { localStorage.setItem(key,index); } catch {}
  }
  themes.forEach(([name,base,accent,light],index)=>{
    const button = document.createElement("button");
    button.innerHTML = '<i style="background:linear-gradient(125deg,'+base+' 35%,'+accent+' 36% 66%,'+light+' 67%)"></i>'+name;
    button.onclick = () => choose(index);
    picker.append(button);
  });
  const defaultTheme = 5; // Champagne Gold
  let saved;
  try { saved = localStorage.getItem(key); } catch {}
  const selected = themes.findIndex((_, index) => String(index) === saved);
  choose(selected < 0 ? defaultTheme : selected);
  trigger.onclick = () => {
    picker.hidden = !picker.hidden;
    trigger.setAttribute("aria-expanded",!picker.hidden);
  };
  document.addEventListener("keydown",e=>{
    if(e.key==="Escape" && !picker.hidden && !document.querySelector("dialog[open]")){
      trigger.click();
      trigger.focus();
    }
  });
})();
