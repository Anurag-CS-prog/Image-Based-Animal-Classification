const imageInput = document.getElementById("imageInput");
const uploadArea = document.getElementById("uploadArea");
const browseButton = document.getElementById("browseButton");

const fileName = document.getElementById("fileName");
const preview = document.getElementById("preview");

const predictButton = document.getElementById("predictButton");
const loading = document.getElementById("loading");
const errorMessage = document.getElementById("errorMessage");

const result = document.getElementById("result");
const prediction = document.getElementById("prediction");
const confidence = document.getElementById("confidence");
const confidenceBar = document.getElementById("confidenceBar");

let selectedImage = null;
let previewURL = null;


// Open file browser
browseButton.addEventListener("click", () => {
    imageInput.click();
});


// Select image
imageInput.addEventListener("change", () => {
    handleImage(imageInput.files[0]);
});


// Drag and drop events
uploadArea.addEventListener("dragover", (event) => {
    event.preventDefault();
    uploadArea.classList.add("drag-active");
});

uploadArea.addEventListener("dragleave", (event) => {
    if (!uploadArea.contains(event.relatedTarget)) {
        uploadArea.classList.remove("drag-active");
    }
});

uploadArea.addEventListener("drop", (event) => {
    event.preventDefault();
    uploadArea.classList.remove("drag-active");

    const file = event.dataTransfer.files[0];

    if (!file) return;

    handleImage(file);
});


// Image validation and preview
function handleImage(file) {

    selectedImage = null;

    result.hidden = true;
    errorMessage.textContent = "";
    predictButton.disabled = true;

    if (previewURL) {
        URL.revokeObjectURL(previewURL);
        previewURL = null;
    }

    preview.hidden = true;
    imageInput.value = "";

    if (!file) {
        fileName.textContent = "No image selected";
        return;
    }

    const allowedTypes = [
        "image/jpeg",
        "image/png",
        "image/webp"
    ];

    if (!allowedTypes.includes(file.type)) {
        errorMessage.textContent =
            "Please select a JPG, JPEG, PNG or WEBP image.";

        fileName.textContent = "Invalid image file";
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        errorMessage.textContent =
            "Image size must be less than 10 MB.";

        fileName.textContent = "Image is too large";
        return;
    }

    selectedImage = file;

    // Keep selected or dropped image in input
    const transfer = new DataTransfer();
    transfer.items.add(file);
    imageInput.files = transfer.files;

    fileName.textContent =
        file.name + " (" +
        (file.size / (1024 * 1024)).toFixed(2) +
        " MB)";

    previewURL = URL.createObjectURL(file);
    preview.src = previewURL;
    preview.hidden = false;

    predictButton.disabled = false;
}


// Automatic animal prediction
predictButton.addEventListener("click", async () => {

    if (!selectedImage) {
        errorMessage.textContent =
            "Please upload an image first.";
        return;
    }

    const formData = new FormData();
    formData.append("file", selectedImage);

    predictButton.disabled = true;
    loading.hidden = false;
    result.hidden = true;
    errorMessage.textContent = "";

    try {

        // Backend automatically selects the suitable model
        const response = await fetch("/predict/auto", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Prediction failed."
            );
        }

        prediction.textContent = data.prediction;

        const score = Number(data.confidence);

        if (!Number.isFinite(score)) {
            throw new Error(
                "Invalid confidence received from server."
            );
        }

        confidence.textContent = score.toFixed(2) + "%";

        confidenceBar.style.width =
            Math.max(0, Math.min(100, score)) + "%";

        result.hidden = false;

    } catch (error) {

        errorMessage.textContent = error.message;

    } finally {

        loading.hidden = true;
        predictButton.disabled = !selectedImage;

    }
});