// State variables
let currentUserType = "vendor"; // 'vendor' or 'customer'
let currentAuthMode = "register"; // 'register' or 'login'

function switchUserType(type) {
    currentUserType = type;

    document.getElementById("tab-vendor").classList.remove("active");
    document.getElementById("tab-customer").classList.remove("active");
    document.getElementById(`tab-${type}`).classList.add("active");

    clearPortalNotice();
    updateVisibleForm();
}

function toggleAuthMode(mode) {
    currentAuthMode = mode;
    document.getElementById("main-title").innerText =
        mode === "register" ? "Create an Account" : "Welcome Back";

    if (mode === "register") {
        document.getElementById("register-forms").classList.add("active");
        document.getElementById("login-forms").classList.remove("active");
    } else {
        document.getElementById("login-forms").classList.add("active");
        document.getElementById("register-forms").classList.remove("active");
    }

    clearPortalNotice();
    updateVisibleForm();
}

function updateVisibleForm() {
    document.getElementById("form-vendor-reg").style.display = "none";
    document.getElementById("form-customer-reg").style.display = "none";
    document.getElementById("form-vendor-login").style.display = "none";
    document.getElementById("form-customer-login").style.display = "none";

    const targetFormId = `form-${currentUserType}-${currentAuthMode === "register" ? "reg" : "login"}`;
    document.getElementById(targetFormId).style.display = "block";
}

function showPortalNotice(message) {
    const notice = document.getElementById("portal-notice");
    if (!notice) return;
    notice.textContent = message;
    notice.hidden = false;
}

function clearPortalNotice() {
    const notice = document.getElementById("portal-notice");
    if (!notice) return;
    notice.hidden = true;
    notice.textContent = "";
}

document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll(".user-form").forEach((form) => {
        form.addEventListener("submit", (event) => {
            event.preventDefault();
            showPortalNotice(
                "Account onboarding UI preview: authentication and vendor database endpoints are not connected yet. Return to Occasia Search to test the live AI discovery engine."
            );
        });
    });
});
