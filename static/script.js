const clearBtn = document.getElementById("clearBtn");
const tweetInput = document.getElementById("tweet");
const analyzeBtn = document.getElementById("analyzeBtn");

const charCount = document.getElementById("charCount");
const loading = document.getElementById("loading");
const errorBox = document.getElementById("error");

const result = document.getElementById("result");
const prediction = document.getElementById("prediction");
const confidence = document.getElementById("confidence");
const probabilities = document.getElementById("probabilities");


// Character counter
tweetInput.addEventListener("input", () => {
    charCount.textContent = tweetInput.value.length;
});


// Analyze button
analyzeBtn.addEventListener("click", async () => {

    const tweet = tweetInput.value.trim();

    // Clear previous error
    errorBox.classList.add("hidden");
    errorBox.textContent = "";

    // Validate input
    if (!tweet) {
        errorBox.textContent = "Please enter a tweet.";
        errorBox.classList.remove("hidden");
        return;
    }

    // Show loading
    loading.classList.remove("hidden");
    analyzeBtn.disabled = true;

    // Hide previous result
    result.classList.add("hidden");

    try {

        const response = await fetch("/predict", {
            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                tweet: tweet
            })
        });


        const data = await response.json();


        // Handle API errors
        if (!response.ok) {
            throw new Error(
                data.detail || "Prediction failed."
            );
        }


        // Display prediction
        prediction.textContent = data.prediction;

        confidence.textContent =
            `${data.confidence.toFixed(2)}%`;


        // Clear previous probabilities
        probabilities.innerHTML = "";


        // Display all probabilities
        for (const [className, probability] of Object.entries(
            data.probabilities
        )) {

            const probabilityDiv =
                document.createElement("div");

            probabilityDiv.className = "probability";


            probabilityDiv.innerHTML = `
                <div class="probability-header">
                    <span>${formatClassName(className)}</span>
                    <span>${probability.toFixed(2)}%</span>
                </div>

                <div class="progress-container">
                    <div
                        class="progress-bar"
                        style="width: ${probability}%"
                    ></div>
                </div>
            `;


            probabilities.appendChild(probabilityDiv);
        }


        // Show results
        result.classList.remove("hidden");


    } catch (error) {

        errorBox.textContent =
            error.message || "Something went wrong.";

        errorBox.classList.remove("hidden");

    } finally {

        loading.classList.add("hidden");
        analyzeBtn.disabled = false;
    }
});


// Convert category names to readable text
function formatClassName(className) {

    return className
        .replaceAll("_", " ")
        .replace(/\b\w/g, letter => letter.toUpperCase());
}

clearBtn.addEventListener("click", () => {

    tweetInput.value = "";
    charCount.textContent = "0";

    result.classList.add("hidden");

    errorBox.classList.add("hidden");
    errorBox.textContent = "";

    loading.classList.add("hidden");

    analyzeBtn.disabled = false;

    tweetInput.focus();
});