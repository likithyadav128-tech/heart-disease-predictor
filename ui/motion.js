const scene = document.querySelector(".scene");
function depth(x, y) {
  scene.style.setProperty("--x", x + "px");
  scene.style.setProperty("--y", y + "px");
}
scene.addEventListener("pointermove", event => {
  if (stopped || event.pointerType !== "mouse") return;
  const box = scene.getBoundingClientRect();
  depth(28 * ((event.clientX - box.left) / box.width - .5),
        28 * ((event.clientY - box.top) / box.height - .5));
});
scene.addEventListener("pointerleave", () => depth(0, 0));

function updateCompletion() {
  const form = document.querySelector("#manual");
  if (!form) return;
  let meter = form.querySelector(".completion");
  if (!meter) {
    meter = document.createElement("div");
    meter.className = "completion";
    meter.innerHTML = '<span aria-live="polite"></span><div aria-hidden="true"><i></i></div>';
    form.prepend(meter);
  }
  const fields = [...form.querySelectorAll("input,select")];
  const count = fields.filter(field => field.value && field.validity.valid).length;
  meter.firstChild.textContent = count + " of " + fields.length + " complete";
  meter.querySelector("i").style.width = 100 * count / fields.length + "%";
}
W.addEventListener("input", updateCompletion);
new MutationObserver(records => {
  if (records.some(record => record.target === W || record.target.id === "bodyarea"))
    updateCompletion();
}).observe(W, {childList:true, subtree:true});
updateCompletion();
