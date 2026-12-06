"use strict";

const form = document.querySelector("#prediction-form");
const exampleButton = document.querySelector("#load-example");
const submitButton = document.querySelector("#submit-prediction");
const formError = document.querySelector("#form-error");
const resultCard = document.querySelector("#result-card");
const resultPrice = document.querySelector("#predicted-price");
const resultStatus = document.querySelector("#result-status");
const resultSummary = document.querySelector("#result-summary");
const fields = Array.from(form.querySelectorAll("input[name], select[name]"));

const emptyPrice = resultPrice.textContent;
const idleStatus = resultStatus.textContent;
const defaultSubmitLabel = submitButton.textContent;
const dollars = new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: 2,
});
const wholeNumber = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });

let activeRequest = null;

function showFieldError(field, message = "") {
    const error = document.getElementById("error-" + field.name);
    error.textContent = message;
    error.hidden = !message;
    if (message) {
        field.setAttribute("aria-invalid", "true");
    } else {
        field.removeAttribute("aria-invalid");
    }
}

function showFormError(message = "") {
    formError.textContent = message;
    formError.hidden = !message;
}

function validationMessage(field) {
    if (field.validity.badInput) return "Enter a valid number.";
    if (field.validity.valueMissing) {
        return field.tagName === "SELECT" ? "Choose an option." : "Enter a value.";
    }
    if (field.validity.rangeUnderflow) return "Enter at least " + field.min + ".";
    if (field.validity.rangeOverflow) return "Enter at most " + field.max + ".";
    if (field.validity.stepMismatch) return "Enter a whole number.";
    if (field.name === "median_income" && field.valueAsNumber <= 0) {
        return "Enter an income greater than zero.";
    }
    if (field.name === "total_bedrooms" && field.valueAsNumber > form.elements.total_rooms.valueAsNumber) {
        return "Bedrooms cannot exceed total rooms.";
    }
    return "";
}

function readValues() {
    const values = {};
    let firstError = null;
    for (const field of fields) {
        const message = validationMessage(field);
        showFieldError(field, message);
        if (message) firstError ??= field;
        values[field.name] = field.tagName === "SELECT"
            ? field.value
            : field.value === "" ? null : field.valueAsNumber;
    }

    if (firstError) {
        showFormError("Check the highlighted fields and try again.");
        firstError.focus();
        return null;
    }
    return values;
}

function showResult(state, status = idleStatus, price = null, values = null) {
    resultCard.dataset.state = state;
    resultPrice.textContent = price === null ? emptyPrice : dollars.format(price);
    resultStatus.textContent = status;
    if (resultSummary) {
        resultSummary.hidden = values === null;
        resultSummary.textContent = values === null
            ? ""
            : wholeNumber.format(values.households) + " households"
                + " · " + wholeNumber.format(values.population) + " residents";
    }
}

function setBusy(busy) {
    submitButton.disabled = busy;
    exampleButton.disabled = busy;
    form.setAttribute("aria-busy", String(busy));
    submitButton.textContent = busy ? "Calculating…" : defaultSubmitLabel;
}

function cancelRequest() {
    if (!activeRequest) return;
    activeRequest.abort();
    activeRequest = null;
    setBusy(false);
}

async function requestJSON(path, options) {
    let response;
    try {
        response = await fetch(path, options);
    } catch (error) {
        if (error.name === "AbortError") throw error;
        throw new Error("The prediction server is unavailable. Start the web app and try again.");
    }

    const data = await response.json().catch(() => {
        throw new Error("The server returned an unexpected response. Please try again.");
    });
    if (!response.ok) {
        throw new Error(data.error || "The prediction could not be completed. Please try again.");
    }
    return data;
}

function revealResult() {
    const bounds = resultPrice.getBoundingClientRect();
    if (bounds.bottom > window.innerHeight || bounds.top < 0) {
        const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        resultCard.scrollIntoView({ behavior: reduceMotion ? "instant" : "smooth", block: "start" });
    }
}

async function estimate(values, signal) {
    const data = await requestJSON("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(values),
        signal,
    });
    if (signal.aborted) return;
    if (!Number.isFinite(data.price)) {
        throw new Error("The server returned an invalid price. Please try again.");
    }
    showResult("ready", "Estimate ready.", data.price, values);
    revealResult();
}

async function runRequest(task, message) {
    cancelRequest();
    const request = new AbortController();
    activeRequest = request;
    showFormError();
    showResult("loading", message);
    setBusy(true);

    try {
        await task(request.signal);
    } catch (error) {
        if (request.signal.aborted) return;
        const errorMessage = error.message || "The prediction could not be completed. Please try again.";
        showFormError(errorMessage);
        showResult("error", "An estimate could not be calculated.");
    } finally {
        if (activeRequest === request) {
            activeRequest = null;
            setBusy(false);
        }
    }
}

form.addEventListener("submit", (event) => {
    event.preventDefault();
    const values = readValues();
    if (values) runRequest((signal) => estimate(values, signal), "Calculating the estimate…");
});

exampleButton.addEventListener("click", () => {
    runRequest(async (signal) => {
        const values = await requestJSON("/api/demo", { signal });
        if (signal.aborted) return;
        for (const field of fields) {
            field.value = values[field.name] ?? "";
            showFieldError(field);
        }
        await estimate(values, signal);
    }, "Loading the example…");
});

form.addEventListener("reset", () => {
    cancelRequest();
    for (const field of fields) showFieldError(field);
    showFormError();
    showResult("idle");
});

function handleEdit(event) {
    if (!fields.includes(event.target)) return;
    cancelRequest();
    showFieldError(event.target);
    if (event.target.name === "total_rooms") {
        showFieldError(form.elements.total_bedrooms);
    }
    showFormError();
    showResult("idle");
}

form.addEventListener("input", handleEdit);
form.addEventListener("change", handleEdit);
