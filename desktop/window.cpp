#include <webkit2/webkit2.h>

#include <fstream>
#include <iostream>
#include <string>

namespace {

struct Window {
    GtkWindow* frame;
    std::string origin;
    std::string url;
};

bool is_wsl()
{
    std::ifstream kernel("/proc/sys/kernel/osrelease");
    std::string release;
    return std::getline(kernel, release) &&
           (release.find("microsoft") != std::string::npos || release.find("Microsoft") != std::string::npos);
}

gboolean decide_policy(WebKitWebView*, WebKitPolicyDecision* decision,
                       WebKitPolicyDecisionType type, Window* window)
{
    if (type != WEBKIT_POLICY_DECISION_TYPE_NAVIGATION_ACTION &&
        type != WEBKIT_POLICY_DECISION_TYPE_NEW_WINDOW_ACTION) return FALSE;

    auto* action = webkit_navigation_policy_decision_get_navigation_action(
        WEBKIT_NAVIGATION_POLICY_DECISION(decision));
    const std::string uri = webkit_uri_request_get_uri(webkit_navigation_action_get_request(action));
    if (uri.compare(0, window->origin.size(), window->origin) == 0) {
        if (type == WEBKIT_POLICY_DECISION_TYPE_NAVIGATION_ACTION) return FALSE;
        if (webkit_navigation_action_is_user_gesture(action)) {
            gtk_show_uri_on_window(window->frame, uri.c_str(), GDK_CURRENT_TIME, nullptr);
        }
    } else if (uri == "about:blank" && type == WEBKIT_POLICY_DECISION_TYPE_NAVIGATION_ACTION) {
        return FALSE;
    }
    webkit_policy_decision_ignore(decision);
    return TRUE;
}

gboolean load_failed(WebKitWebView* view, WebKitLoadEvent, const gchar*, GError* error, Window* window)
{
    if (g_error_matches(error, WEBKIT_NETWORK_ERROR, WEBKIT_NETWORK_ERROR_CANCELLED) ||
        g_error_matches(error, WEBKIT_POLICY_ERROR, WEBKIT_POLICY_ERROR_FRAME_LOAD_INTERRUPTED_BY_POLICY_CHANGE)) {
        return FALSE;
    }
    const auto page = "<!doctype html><html lang=zh-CN><meta charset=utf-8>"
        "<title>采集检测</title><style>body{font:16px system-ui;padding:32px;"
        "background:#111821;color:#e8edf3}a{color:#a9f5e8}</style>"
        "<h1>无法连接检测服务</h1><p>请启动本机检测服务后重试。</p><a href='" +
        window->url + "'>重试</a> <button onclick='window.webkit.messageHandlers.inspectionClose.postMessage(null)'>关闭窗口</button>";
    webkit_web_view_load_html(view, page.c_str(), nullptr);
    return TRUE;
}

} // namespace

int main(int argc, char** argv)
{
    const std::string value = argc >= 2 ? argv[1] : "8100";
    const std::string mode = argc >= 3 ? argv[2] : "workbench";
    if (argc > 3 || (mode != "workbench" && mode != "detection") || value.empty() || value.size() > 5 ||
        value.find_first_not_of("0123456789") != std::string::npos ||
        std::stoi(value) < 1 || std::stoi(value) > 65535) {
        std::cerr << "用法：inspection_window [HTTP 端口] [workbench|detection]\n";
        return 2;
    }
    const bool wsl = is_wsl();
    // WSLg may probe EGL before WebKit applies its acceleration policy.
    if (wsl) g_setenv("LIBGL_ALWAYS_SOFTWARE", "1", FALSE);
    if (!gtk_init_check(nullptr, nullptr)) {
        std::cerr << "无法连接 Linux 图形会话，请在 Ubuntu 桌面或 WSLg 中启动。\n";
        return 1;
    }
    const bool detection = mode == "detection";
    const auto origin = "http://127.0.0.1:" + std::to_string(std::stoi(value)) + "/";
    Window window{GTK_WINDOW(gtk_window_new(GTK_WINDOW_TOPLEVEL)), origin, origin + (detection ? "detection" : "")};
    auto* settings = webkit_settings_new();
    if (wsl) {
        webkit_settings_set_hardware_acceleration_policy(settings, WEBKIT_HARDWARE_ACCELERATION_POLICY_NEVER);
    }
    auto* view = WEBKIT_WEB_VIEW(webkit_web_view_new_with_settings(settings));
    g_object_unref(settings);
    auto* messages = webkit_web_view_get_user_content_manager(view);
    g_signal_connect(messages, "script-message-received::inspectionClose",
        G_CALLBACK(+[](WebKitUserContentManager*, WebKitJavascriptResult*, GtkWindow* frame) {
            gtk_window_close(frame);
        }), window.frame);
    webkit_user_content_manager_register_script_message_handler(messages, "inspectionClose");
    gtk_window_set_title(window.frame, detection ? "相机缺陷检测 · 采集检测" : "相机缺陷检测 · 工作台");
    gtk_window_set_decorated(window.frame, FALSE);
    gtk_window_set_default_size(window.frame, 1240, 820);
    gtk_container_add(GTK_CONTAINER(window.frame), GTK_WIDGET(view));
    g_signal_connect(window.frame, "destroy", G_CALLBACK(gtk_main_quit), nullptr);
    g_signal_connect(view, "decide-policy", G_CALLBACK(decide_policy), &window);
    g_signal_connect(view, "load-failed", G_CALLBACK(load_failed), &window);
    webkit_web_view_load_uri(view, window.url.c_str());
    gtk_widget_show_all(GTK_WIDGET(window.frame));
    gtk_main();
}
