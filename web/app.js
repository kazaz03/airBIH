const $ = (id) => document.getElementById(id);
const clock = (iso) => new Date(iso).toLocaleTimeString("bs-BA",
  { hour: "2-digit", minute: "2-digit", hourCycle: "h23", timeZone: "Europe/Sarajevo" });
let data = null;

// Jedna tačka za svaki mikrogram PM2.5 u kubnom metru
function drawSpecks(count) {
  const canvas = $("specks"), ctx = canvas.getContext("2d");
  let seed = 7;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  for (let i = 0; i < count; i++) {
    ctx.beginPath();
    ctx.arc(8 + random() * (canvas.width - 16), 8 + random() * (canvas.height - 16), 2 + random() * 4, 0, 7);
    ctx.fill();
  }
}

function show(index) {
  const hour = data.hours[index];
  const name = hour.category.toLowerCase();
  document.body.dataset.level = hour.level;
  $("headline").textContent = index === 0 ? `Zrak je sada ${name}` : `U ${clock(hour.time)} zrak će biti ${name}`;
  $("advice").textContent = hour.advice;
  $("detail").textContent = `Procjena ${Math.round(hour.pm25)} µg/m³ PM2.5, moguće do ${Math.round(hour.high)}.`;
  $("caption").textContent = `Broj tačaka: ${Math.round(hour.pm25)}, po jedna za svaki mikrogram čestica u kubnom metru.`;
  drawSpecks(Math.round(hour.pm25));
  document.querySelectorAll(".hour").forEach((el, i) => el.setAttribute("aria-pressed", i === index));
}

function render() {
  const top = Math.max(100, ...data.hours.map((h) => h.high));
  $("chart").replaceChildren(...data.hours.map((hour, i) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "hour";
    button.setAttribute("aria-label", `${clock(hour.time)}, ${hour.category}, ${Math.round(hour.pm25)} mikrograma`);
    button.innerHTML = `<div class="bar"><i style="height:${(hour.pm25 / top) * 100}%"></i>` +
      `<b style="bottom:${(hour.high / top) * 100}%"></b></div><span>${clock(hour.time).slice(0, 2)}</span>`;
    button.onclick = () => show(i);
    return button;
  }));
  const best = data.best;
  $("best").textContent = best
    ? `Najčistije za izlazak: ${clock(best.from)} do ${clock(best.to)}, oko ${Math.round(best.pm25)} µg/m³`
    : "Naredni sati";
  $("measured").textContent =
    `Zadnje mjerenje u ${clock(data.measured.time)}: ${Math.round(data.measured.pm25)} µg/m³`;
  show(0);
}

async function load(refresh = false) {
  const button = $("refresh");
  button.disabled = true;
  button.textContent = "Osvježavam…";
  try {
    const response = await fetch(`/api/forecast${refresh ? "?refresh=true" : ""}`);
    if (!response.ok) throw new Error((await response.json()).detail);
    data = await response.json();
    render();
  } catch (error) {
    const message = "Prognoza nije učitana. Provjerite server i pritisnite Osvježi.";
    if (data) $("measured").textContent = "Osvježavanje nije uspjelo, prikazana je ranija prognoza.";
    else { $("headline").textContent = "Nema prognoze"; $("advice").textContent = message; }
  } finally {
    button.disabled = false;
    button.textContent = "Osvježi";
  }
}

$("refresh").onclick = () => load(true);
load();
