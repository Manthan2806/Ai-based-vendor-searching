(() => {
    "use strict";

    const ALLOWED_EXTENSIONS = [".png", ".jpg", ".jpeg", ".webp"];
    const ALLOWED_MIME_TYPES = new Set([
        "image/png",
        "image/jpeg",
        "image/jpg",
        "image/webp",
    ]);
    const MAX_FILE_BYTES = 15 * 1024 * 1024;

    const state = {
        selectedFile: null,
        previewObjectUrl: null,
        isSearching: false,
        backendOnline: false,
        catalogItems: [],
        activeCategoryFilter: "all",
        hasActiveSearch: false,
        lastQueryMode: null,
        activeModalItem: null,
        activeModalImageUrl: null,
        activeModalFilename: null,
    };

    // DOM references
    const navToggle = document.getElementById("nav-toggle");
    const primaryNav = document.getElementById("primary-nav");

    const engineStatus = document.getElementById("engine-status");
    const queryInput = document.getElementById("query-input");
    const imageInput = document.getElementById("image-input");
    const dropzone = document.getElementById("dropzone");
    const previewCard = document.getElementById("image-preview-card");
    const previewImg = document.getElementById("image-preview-img");
    const previewFilename = document.getElementById("preview-filename");
    const previewFilesize = document.getElementById("preview-filesize");
    const replaceImageBtn = document.getElementById("replace-image-btn");
    const removeImageBtn = document.getElementById("remove-image-btn");

    const modePillText = document.getElementById("mode-pill-text");
    const modePillImage = document.getElementById("mode-pill-image");
    const modePillHybrid = document.getElementById("mode-pill-hybrid");
    const activeModeSummary = document.getElementById("active-mode-summary");

    const searchForm = document.getElementById("search-form");
    const searchSubmitBtn = document.getElementById("search-submit-btn");
    const searchBtnLabel = searchSubmitBtn.querySelector(".btn-label");
    const searchBtnSpinner = searchSubmitBtn.querySelector(".btn-spinner");
    const resetSearchBtn = document.getElementById("reset-search-btn");

    const searchAlert = document.getElementById("search-alert");
    const alertTitle = document.getElementById("alert-title");
    const alertMessage = document.getElementById("alert-message");
    const alertClose = document.getElementById("alert-close");

    const resultsEyebrow = document.getElementById("results-eyebrow");
    const resultsHeading = document.getElementById("results-heading");
    const resultsSubtext = document.getElementById("results-subtext");
    const showAllBtn = document.getElementById("show-all-btn");
    const filterChips = document.querySelectorAll("[data-filter-category]");

    const loadingSkeletons = document.getElementById("loading-skeletons");
    const resultsGrid = document.getElementById("results-grid");
    const emptyState = document.getElementById("empty-state");
    const emptyTryExampleBtn = document.getElementById("empty-try-example-btn");
    const emptyShowAllBtn = document.getElementById("empty-show-all-btn");
    const offlineState = document.getElementById("offline-state");
    const offlineStateDesc = document.getElementById("offline-state-desc");
    const retryConnectionBtn = document.getElementById("retry-connection-btn");

    const detailModal = document.getElementById("detail-modal");
    const modalClose = document.getElementById("modal-close");
    const modalDismissBtn = document.getElementById("modal-dismiss-btn");
    const modalImg = document.getElementById("modal-img");
    const modalGalleryStrip = document.getElementById("modal-gallery-strip");
    const modalBadge = document.getElementById("modal-badge");
    const modalSourceBadge = document.getElementById("modal-source-badge");
    const modalTitle = document.getElementById("modal-title");
    const modalSummary = document.getElementById("modal-summary");
    const modalCategory = document.getElementById("modal-category");
    const modalVendor = document.getElementById("modal-vendor");
    const modalLocation = document.getElementById("modal-location");
    const modalFilename = document.getElementById("modal-filename");
    const modalIndex = document.getElementById("modal-index");
    const modalScoreRow = document.getElementById("modal-score-row");
    const modalScore = document.getElementById("modal-score");
    const modalModeRow = document.getElementById("modal-mode-row");
    const modalMode = document.getElementById("modal-mode");
    const modalSimilarBtn = document.getElementById("modal-similar-btn");
    const modalEnquiryBtn = document.getElementById("modal-enquiry-btn");
    const modalEnquiryDrawer = document.getElementById("modal-enquiry-drawer");
    const modalEnquiryNote = document.getElementById("modal-enquiry-note");
    const modalEnquiryBrief = document.getElementById("modal-enquiry-brief");
    const copyBriefBtn = document.getElementById("copy-brief-btn");

    // ── Utilities ───────────────────────────────────────────────────────────

    function formatBytes(bytes) {
        if (bytes < 1024) return `${bytes} B`;
        if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
        return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
    }

    function formatModeLabel(mode) {
        if (mode === "hybrid") return "Combined Text + Image";
        if (mode === "image") return "Image Search";
        return "Text Search";
    }

    function showAlert(title, message) {
        alertTitle.textContent = title;
        alertMessage.textContent = message;
        searchAlert.classList.remove("hidden");
    }

    function hideAlert() {
        searchAlert.classList.add("hidden");
    }

    function setEngineStatus(status, text) {
        const dot = engineStatus.querySelector(".status-dot");
        const label = engineStatus.querySelector(".status-text");
        dot.className = "status-dot";
        if (status === "online") {
            dot.classList.add("status-online");
        } else if (status === "offline") {
            dot.classList.add("status-offline");
        } else {
            dot.classList.add("status-checking");
        }
        label.textContent = text;
    }

    function setActiveFilterChip(slug) {
        state.activeCategoryFilter = slug;
        filterChips.forEach((chip) => {
            const isMatch = chip.getAttribute("data-filter-category") === slug;
            chip.classList.toggle("is-active", isMatch);
        });
    }

    function updateCategoryCounts(categories) {
        if (!Array.isArray(categories)) return;
        categories.forEach((cat) => {
            const badge = document.querySelector(`[data-count-slug="${cat.slug}"]`);
            if (badge && typeof cat.item_count === "number") {
                badge.textContent = `${cat.item_count} Indexed Sample${cat.item_count === 1 ? "" : "s"}`;
            }
        });
    }

    function updateModeIndicators() {
        const hasText = queryInput.value.trim().length > 0;
        const hasImage = Boolean(state.selectedFile);

        modePillText.classList.remove("is-active");
        modePillImage.classList.remove("is-active");
        modePillHybrid.classList.remove("is-active");

        if (hasText && hasImage) {
            modePillHybrid.classList.add("is-active");
            activeModeSummary.innerHTML =
                "Active mode: <strong>Combined Text + Image Fusion</strong> (CLIP multimodal search)";
        } else if (hasImage) {
            modePillImage.classList.add("is-active");
            activeModeSummary.innerHTML =
                "Active mode: <strong>Image Visual Search</strong> (matching uploaded reference photo)";
        } else if (hasText) {
            modePillText.classList.add("is-active");
            activeModeSummary.innerHTML =
                "Active mode: <strong>Text Aesthetic Search</strong> (matching semantic description)";
        } else {
            modePillText.classList.add("is-active");
            activeModeSummary.textContent =
                "Enter a style description, upload a photo, or combine both to search.";
        }

        if (hasText || hasImage || state.hasActiveSearch) {
            resetSearchBtn.classList.remove("hidden");
        } else {
            resetSearchBtn.classList.add("hidden");
        }
    }

    function setSearchingState(isLoading) {
        state.isSearching = isLoading;
        searchSubmitBtn.disabled = isLoading;
        resetSearchBtn.disabled = isLoading;

        if (isLoading) {
            searchBtnLabel.textContent = "Searching...";
            searchBtnSpinner.classList.remove("hidden");
            loadingSkeletons.classList.remove("hidden");
            resultsGrid.classList.add("hidden");
            emptyState.classList.add("hidden");
            offlineState.classList.add("hidden");
        } else {
            searchBtnLabel.textContent = "Search Portfolio";
            searchBtnSpinner.classList.add("hidden");
            loadingSkeletons.classList.add("hidden");
        }
    }

    // ── Image Selection & Validation ────────────────────────────────────────

    function isAllowedImageFile(file) {
        if (!file) return false;
        const lowerName = (file.name || "").toLowerCase();
        const hasValidExt = ALLOWED_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
        const hasValidMime = file.type ? ALLOWED_MIME_TYPES.has(file.type.toLowerCase()) : false;
        return hasValidMime || hasValidExt;
    }

    function clearSelectedImage() {
        if (state.previewObjectUrl) {
            URL.revokeObjectURL(state.previewObjectUrl);
            state.previewObjectUrl = null;
        }
        state.selectedFile = null;
        imageInput.value = "";
        previewImg.src = "";
        previewCard.classList.add("hidden");
        dropzone.classList.remove("hidden");
        updateModeIndicators();
    }

    function handleSelectedFile(file) {
        hideAlert();
        if (!file) return;

        if (!isAllowedImageFile(file)) {
            imageInput.value = "";
            showAlert(
                "Unsupported file format",
                "Please choose a PNG, JPG, JPEG, or WebP image file."
            );
            return;
        }

        if (file.size === 0) {
            imageInput.value = "";
            showAlert("Empty file", "That image file appears to be empty. Please select another photo.");
            return;
        }

        if (file.size > MAX_FILE_BYTES) {
            imageInput.value = "";
            showAlert(
                "Image too large",
                "Please choose an image smaller than 15 MB."
            );
            return;
        }

        if (state.previewObjectUrl) {
            URL.revokeObjectURL(state.previewObjectUrl);
        }

        try {
            const objectUrl = URL.createObjectURL(file);
            state.selectedFile = file;
            state.previewObjectUrl = objectUrl;
            previewImg.src = objectUrl;
            previewFilename.textContent = file.name;
            previewFilesize.textContent = formatBytes(file.size);
            dropzone.classList.add("hidden");
            previewCard.classList.remove("hidden");
            updateModeIndicators();
        } catch {
            clearSelectedImage();
            showAlert(
                "Upload preview error",
                "We could not preview that file in your browser. Please try a different image."
            );
        }
    }

    // ── Rendering Results & Catalog ─────────────────────────────────────────

    function createPortfolioCard(item, isSearchResult, queryMode) {
        const card = document.createElement("article");
        card.className = "portfolio-card";

        const titleText = item.vendor_name || item.portfolio_title || item.display_title;
        const categoryText = item.category || "Event Portfolio";
        const isSample = item.is_sample !== false;
        const locationText = item.location
            ? item.location
            : "Demo Dataset · Location not listed";

        const media = document.createElement("div");
        media.className = "card-media";

        const img = document.createElement("img");
        img.src = item.image_url;
        img.alt = `${titleText} — ${categoryText}`;
        img.loading = "lazy";
        media.appendChild(img);

        if (isSearchResult && item.rank) {
            const badge = document.createElement("span");
            badge.className = "rank-badge";
            badge.textContent = item.rank === 1 ? "Top Match" : `#${item.rank} Match`;
            media.appendChild(badge);
        }

        const body = document.createElement("div");
        body.className = "card-body";

        const topMeta = document.createElement("div");
        topMeta.className = "card-top-meta";

        const catPill = document.createElement("span");
        catPill.className = "card-category-pill";
        catPill.textContent = categoryText;

        const sourceBadge = document.createElement("span");
        sourceBadge.className = isSample ? "source-badge source-sample" : "source-badge source-verified";
        sourceBadge.textContent = isSample ? "Sample Portfolio" : "Onboarded Vendor";

        topMeta.append(catPill, sourceBadge);

        const title = document.createElement("h3");
        title.className = "card-title";
        title.textContent = titleText;

        const vendorMeta = document.createElement("p");
        vendorMeta.className = "card-vendor-meta";
        vendorMeta.textContent = locationText;

        const simBox = document.createElement("div");
        simBox.className = "similarity-box";

        if (isSearchResult && typeof item.score === "number") {
            const simRow = document.createElement("div");
            simRow.className = "similarity-row";

            const simLabel = document.createElement("span");
            simLabel.className = "similarity-label";
            simLabel.textContent = "CLIP Cosine Similarity";

            const simValue = document.createElement("span");
            simValue.className = "similarity-value";
            simValue.textContent = item.score.toFixed(3);

            simRow.append(simLabel, simValue);

            const track = document.createElement("div");
            track.className = "similarity-track";

            const fill = document.createElement("div");
            fill.className = "similarity-fill";
            const barWidth = Math.min(Math.max((item.score / 0.42) * 100, 14), 100);
            fill.style.width = `${barWidth.toFixed(0)}%`;
            track.appendChild(fill);

            simBox.append(simRow, track);
        } else {
            const simRow = document.createElement("div");
            simRow.className = "similarity-row";

            const simLabel = document.createElement("span");
            simLabel.className = "similarity-label";
            simLabel.textContent = "FAISS Index ID";

            const simValue = document.createElement("span");
            simValue.className = "similarity-value";
            simValue.textContent = `#${item.index}`;

            simRow.append(simLabel, simValue);
            simBox.appendChild(simRow);
        }

        const actionBtn = document.createElement("button");
        actionBtn.type = "button";
        actionBtn.className = "card-action-btn";
        actionBtn.textContent = "View Portfolio";
        actionBtn.addEventListener("click", () => {
            openDetailModal(item, isSearchResult, queryMode);
        });

        simBox.appendChild(actionBtn);
        body.append(topMeta, title, vendorMeta, simBox);
        card.append(media, body);
        return card;
    }

    function renderCatalogView() {
        hideAlert();
        state.hasActiveSearch = false;
        emptyState.classList.add("hidden");
        offlineState.classList.add("hidden");
        resultsGrid.classList.remove("hidden");
        showAllBtn.classList.add("hidden");
        updateModeIndicators();

        const filtered = state.activeCategoryFilter === "all"
            ? state.catalogItems
            : state.catalogItems.filter((item) => item.category_slug === state.activeCategoryFilter);

        resultsEyebrow.textContent = "Indexed Portfolio";
        resultsHeading.textContent = "Curated Style Showcase";
        resultsSubtext.textContent = filtered.length
            ? `Showing ${filtered.length} of ${state.catalogItems.length} indexed sample portfolios in the FAISS database. Run a search above to rank by visual & semantic similarity.`
            : "No indexed sample portfolios found for this category.";

        resultsGrid.innerHTML = "";
        if (!filtered.length) {
            resultsGrid.classList.add("hidden");
            emptyState.classList.remove("hidden");
            return;
        }

        filtered.forEach((item) => {
            resultsGrid.appendChild(createPortfolioCard(item, false, null));
        });
    }

    function renderSearchResults(data) {
        const results = Array.isArray(data.results) ? data.results : [];
        const mode = data.query_mode || "text";
        state.hasActiveSearch = true;
        state.lastQueryMode = mode;

        showAllBtn.classList.remove("hidden");
        offlineState.classList.add("hidden");
        updateModeIndicators();

        if (!results.length) {
            resultsGrid.innerHTML = "";
            resultsGrid.classList.add("hidden");
            emptyState.classList.remove("hidden");
            resultsEyebrow.textContent = formatModeLabel(mode);
            resultsHeading.textContent = "No Close Matches Above Threshold";
            resultsSubtext.textContent = `Searched ${data.total_indexed ?? state.catalogItems.length} indexed portfolio items (minimum CLIP similarity: ${data.threshold ?? 0.20}).`;
            return;
        }

        emptyState.classList.add("hidden");
        resultsGrid.classList.remove("hidden");
        resultsEyebrow.textContent = `${formatModeLabel(mode)} · ${results.length} Match${results.length === 1 ? "" : "es"}`;
        resultsHeading.textContent = "Matched Vendor Portfolios";
        resultsSubtext.textContent = `Ranked by FAISS cosine similarity across ${data.total_indexed ?? results.length} indexed images (threshold > ${data.threshold ?? 0.20}).`;

        resultsGrid.innerHTML = "";
        results.forEach((item) => {
            resultsGrid.appendChild(createPortfolioCard(item, true, mode));
        });
    }

    // ── Modal Lightbox & Gallery ────────────────────────────────────────────

    function setModalMainImage(imageUrl, captionTitle, filename) {
        state.activeModalImageUrl = imageUrl;
        state.activeModalFilename = filename;
        modalImg.src = imageUrl;
        modalImg.alt = `${captionTitle} (${filename})`;
        modalFilename.textContent = filename;

        modalGalleryStrip.querySelectorAll(".gallery-thumb-btn").forEach((btn) => {
            btn.classList.toggle("is-active", btn.getAttribute("data-gallery-url") === imageUrl);
        });
    }

    function openDetailModal(item, isSearchResult, queryMode) {
        state.activeModalItem = item;
        const isSample = item.is_sample !== false;
        const titleText = item.vendor_name || item.portfolio_title || item.display_title;

        setModalMainImage(item.image_url, titleText, item.filename);

        modalBadge.textContent = isSearchResult && item.rank
            ? `Matched Portfolio · Rank #${item.rank}`
            : "Indexed Portfolio";
        modalSourceBadge.textContent = isSample ? "Sample Portfolio (Demo)" : "Onboarded Vendor";
        modalSourceBadge.className = isSample
            ? "source-badge source-sample"
            : "source-badge source-verified";

        modalTitle.textContent = titleText;
        modalSummary.textContent =
            item.style_summary || "Indexed sample photography stored in the Occasia FAISS vector database.";
        modalCategory.textContent = item.category || "Event Portfolio";
        modalVendor.textContent = item.vendor_name || "Demo Sample (Vendor pending onboarding)";
        modalLocation.textContent = item.location || "Not listed (Demo Sample)";
        modalIndex.textContent = `#${item.index}`;

        if (isSearchResult && typeof item.score === "number") {
            modalScoreRow.classList.remove("hidden");
            modalScore.textContent = item.score.toFixed(4);
        } else {
            modalScoreRow.classList.add("hidden");
        }

        if (isSearchResult && queryMode) {
            modalModeRow.classList.remove("hidden");
            modalMode.textContent = formatModeLabel(queryMode);
        } else {
            modalModeRow.classList.add("hidden");
        }

        // Render interactive category portfolio gallery strip
        const gallery = Array.isArray(item.gallery) ? item.gallery : [];
        modalGalleryStrip.innerHTML = "";
        if (gallery.length > 1) {
            modalGalleryStrip.classList.remove("hidden");
            gallery.forEach((gItem) => {
                const thumbBtn = document.createElement("button");
                thumbBtn.type = "button";
                thumbBtn.className = "gallery-thumb-btn";
                thumbBtn.setAttribute("data-gallery-url", gItem.image_url);
                thumbBtn.title = gItem.portfolio_title;

                const thumbImg = document.createElement("img");
                thumbImg.src = gItem.image_url;
                thumbImg.alt = gItem.portfolio_title;
                thumbBtn.appendChild(thumbImg);

                if (gItem.image_url === item.image_url) {
                    thumbBtn.classList.add("is-active");
                }

                thumbBtn.addEventListener("click", () => {
                    setModalMainImage(gItem.image_url, gItem.portfolio_title, gItem.filename);
                });
                modalGalleryStrip.appendChild(thumbBtn);
            });
        } else {
            modalGalleryStrip.classList.add("hidden");
        }

        // Prepare honest Enquiry / Style Brief drawer (collapsed initially)
        modalEnquiryDrawer.classList.add("hidden");
        copyBriefBtn.textContent = "Copy Style Brief";
        if (isSample) {
            modalEnquiryNote.textContent =
                "Sample portfolio preview: direct vendor contact opens once a business is onboarded for this style. Copy your matched style brief below or register as a vendor.";
        } else {
            modalEnquiryNote.textContent =
                "Onboarded vendor profile: copy your event style brief below when reaching out.";
        }

        const scoreLine = isSearchResult && typeof item.score === "number"
            ? `\nCLIP Cosine Similarity: ${item.score.toFixed(4)}`
            : "";
        modalEnquiryBrief.value =
            `Occasia Event Style Brief\nCategory: ${item.category || "Event Portfolio"}\nReference Style: ${titleText}\nDataset Image: ${item.filename}${scoreLine}`;

        detailModal.classList.remove("hidden");
        document.body.style.overflow = "hidden";
    }

    function closeDetailModal() {
        detailModal.classList.add("hidden");
        document.body.style.overflow = "";
        state.activeModalItem = null;
        state.activeModalImageUrl = null;
        state.activeModalFilename = null;
    }

    // ── Backend Communication ───────────────────────────────────────────────

    async function initializeBackend() {
        setEngineStatus("checking", "Connecting to search engine...");
        offlineState.classList.add("hidden");

        try {
            const [healthRes, catalogRes] = await Promise.all([
                fetch("/api/health"),
                fetch("/api/catalog"),
            ]);

            if (!healthRes.ok || !catalogRes.ok) {
                throw new Error("Backend returned an error status.");
            }

            const healthData = await healthRes.json();
            const catalogData = await catalogRes.json();

            state.backendOnline = true;
            state.catalogItems = Array.isArray(catalogData.items) ? catalogData.items : [];
            updateCategoryCounts(catalogData.categories);
            setEngineStatus(
                "online",
                `CLIP Ready · ${healthData.indexed_images ?? state.catalogItems.length} Indexed Photos`
            );
            renderCatalogView();
        } catch {
            state.backendOnline = false;
            setEngineStatus("offline", "Search backend unreachable");
            resultsGrid.innerHTML = "";
            resultsGrid.classList.add("hidden");
            emptyState.classList.add("hidden");
            offlineState.classList.remove("hidden");
            offlineStateDesc.textContent =
                "Could not connect to the FastAPI CLIP & FAISS backend. Start the server (uvicorn main:app) and click Retry Connection.";
        }
    }

    async function executeSearch({ scrollToResults = true } = {}) {
        if (state.isSearching) return;

        hideAlert();
        const query = queryInput.value.trim();
        const imageFile = state.selectedFile;

        if (!query && !imageFile) {
            showAlert(
                "Add a query or photo",
                "Please enter an event style description, upload an inspiration photo, or combine both."
            );
            queryInput.focus();
            return;
        }

        const formData = new FormData();
        if (query) {
            formData.append("query", query);
        }
        if (imageFile) {
            formData.append("image", imageFile);
        }
        if (state.activeCategoryFilter && state.activeCategoryFilter !== "all") {
            formData.append("category", state.activeCategoryFilter);
        }

        setSearchingState(true);
        if (scrollToResults) {
            document.getElementById("results-section").scrollIntoView({
                behavior: "smooth",
                block: "start",
            });
        }

        try {
            const response = await fetch("/api/search", {
                method: "POST",
                body: formData,
            });

            let payload = null;
            try {
                payload = await response.json();
            } catch {
                payload = null;
            }

            if (!response.ok || !payload || payload.status === "error") {
                const msg =
                    (payload && payload.message) ||
                    "Something went wrong while running the AI search. Please try again.";
                showAlert("Search could not complete", msg);
                if (!state.catalogItems.length) {
                    emptyState.classList.add("hidden");
                } else {
                    resultsGrid.classList.remove("hidden");
                }
                return;
            }

            state.backendOnline = true;
            setEngineStatus(
                "online",
                `CLIP Ready · ${payload.total_indexed ?? state.catalogItems.length} Indexed Photos`
            );
            renderSearchResults(payload);
        } catch {
            state.backendOnline = false;
            setEngineStatus("offline", "Search backend unreachable");
            showAlert(
                "Backend unavailable",
                "Could not reach the Occasia search server. Please ensure FastAPI is running and try again."
            );
            resultsGrid.classList.add("hidden");
            emptyState.classList.add("hidden");
            offlineState.classList.remove("hidden");
        } finally {
            setSearchingState(false);
        }
    }

    // ── Event Listeners ─────────────────────────────────────────────────────

    if (navToggle && primaryNav) {
        navToggle.addEventListener("click", () => {
            const isOpen = primaryNav.classList.toggle("is-open");
            navToggle.setAttribute("aria-expanded", String(isOpen));
        });

        primaryNav.querySelectorAll("a").forEach((link) => {
            link.addEventListener("click", () => {
                primaryNav.classList.remove("is-open");
                navToggle.setAttribute("aria-expanded", "false");
            });
        });
    }

    queryInput.addEventListener("input", () => {
        hideAlert();
        updateModeIndicators();
    });

    modePillText.addEventListener("click", () => queryInput.focus());
    modePillImage.addEventListener("click", () => {
        if (!state.selectedFile) imageInput.click();
    });
    modePillHybrid.addEventListener("click", () => {
        if (!queryInput.value.trim()) {
            queryInput.focus();
        } else if (!state.selectedFile) {
            imageInput.click();
        }
    });

    document.querySelectorAll(".prompt-chip").forEach((chip) => {
        chip.addEventListener("click", () => {
            const promptText = chip.getAttribute("data-prompt") || "";
            setActiveFilterChip("all");
            queryInput.value = promptText;
            updateModeIndicators();
            executeSearch();
        });
    });

    document.querySelectorAll(".category-action").forEach((btn) => {
        btn.addEventListener("click", () => {
            const catQuery = btn.getAttribute("data-category-query") || "";
            const catSlug = btn.getAttribute("data-category-slug") || "all";
            setActiveFilterChip(catSlug);
            queryInput.value = catQuery;
            updateModeIndicators();
            executeSearch({ scrollToResults: true });
        });
    });

    filterChips.forEach((chip) => {
        chip.addEventListener("click", () => {
            const slug = chip.getAttribute("data-filter-category") || "all";
            setActiveFilterChip(slug);
            if (state.hasActiveSearch && (queryInput.value.trim() || state.selectedFile)) {
                executeSearch({ scrollToResults: false });
            } else {
                renderCatalogView();
            }
        });
    });

    // Dropzone interactions
    dropzone.addEventListener("click", () => imageInput.click());
    dropzone.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            imageInput.click();
        }
    });

    dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropzone.classList.add("is-dragover");
    });

    dropzone.addEventListener("dragleave", () => {
        dropzone.classList.remove("is-dragover");
    });

    dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("is-dragover");
        const droppedFiles = e.dataTransfer ? e.dataTransfer.files : null;
        if (droppedFiles && droppedFiles.length > 0) {
            handleSelectedFile(droppedFiles[0]);
        }
    });

    imageInput.addEventListener("change", () => {
        if (imageInput.files && imageInput.files.length > 0) {
            handleSelectedFile(imageInput.files[0]);
        }
    });

    replaceImageBtn.addEventListener("click", () => imageInput.click());
    removeImageBtn.addEventListener("click", () => {
        clearSelectedImage();
        hideAlert();
    });

    alertClose.addEventListener("click", hideAlert);

    resetSearchBtn.addEventListener("click", () => {
        queryInput.value = "";
        clearSelectedImage();
        setActiveFilterChip("all");
        hideAlert();
        renderCatalogView();
    });

    searchForm.addEventListener("submit", (e) => {
        e.preventDefault();
        executeSearch();
    });

    showAllBtn.addEventListener("click", () => {
        setActiveFilterChip("all");
        renderCatalogView();
    });
    emptyShowAllBtn.addEventListener("click", () => {
        setActiveFilterChip("all");
        renderCatalogView();
    });
    emptyTryExampleBtn.addEventListener("click", () => {
        setActiveFilterChip("all");
        queryInput.value =
            "Outdoor garden wedding ceremony with pastel blush floral arch and warm sunlight";
        updateModeIndicators();
        executeSearch();
    });
    retryConnectionBtn.addEventListener("click", initializeBackend);

    // Modal handlers
    modalClose.addEventListener("click", closeDetailModal);
    modalDismissBtn.addEventListener("click", closeDetailModal);
    detailModal.addEventListener("click", (e) => {
        if (e.target === detailModal) {
            closeDetailModal();
        }
    });
    document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && !detailModal.classList.contains("hidden")) {
            closeDetailModal();
        }
    });

    modalEnquiryBtn.addEventListener("click", () => {
        modalEnquiryDrawer.classList.toggle("hidden");
    });

    copyBriefBtn.addEventListener("click", async () => {
        const text = modalEnquiryBrief.value;
        try {
            if (navigator.clipboard && navigator.clipboard.writeText) {
                await navigator.clipboard.writeText(text);
            } else {
                modalEnquiryBrief.select();
                document.execCommand("copy");
            }
            copyBriefBtn.textContent = "Copied!";
            setTimeout(() => {
                copyBriefBtn.textContent = "Copy Style Brief";
            }, 1800);
        } catch {
            modalEnquiryBrief.select();
            copyBriefBtn.textContent = "Select & Ctrl+C";
        }
    });

    modalSimilarBtn.addEventListener("click", async () => {
        const imageUrl = state.activeModalImageUrl;
        const filename = state.activeModalFilename;
        if (!imageUrl || !filename) return;

        try {
            const res = await fetch(imageUrl);
            if (!res.ok) throw new Error("Could not fetch image");
            const blob = await res.blob();
            const file = new File([blob], filename.split("/").pop() || "reference.jpg", {
                type: blob.type || "image/jpeg",
            });
            closeDetailModal();
            setActiveFilterChip("all");
            queryInput.value = "";
            handleSelectedFile(file);
            executeSearch();
        } catch {
            closeDetailModal();
            showAlert(
                "Upload error",
                "Could not load that sample image for similarity search. Please try uploading an image directly."
            );
        }
    });

    // Initialize on page load
    updateModeIndicators();
    initializeBackend();
})();
