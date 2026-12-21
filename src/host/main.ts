const idle = document.getElementById("idle");
if (idle) {
  idle.textContent = "";
  const p = document.createElement("p");
  p.textContent = "Select your Xbox 360 Gears of War 3 (4D5308AB) disc folder or ISO + Title Update 6 to begin.";
  idle.appendChild(p);
}

console.log("[iodine] host loaded");
export {};
