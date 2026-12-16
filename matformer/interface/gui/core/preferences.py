def _call(app, method, params, done):
    def on_done(payload):
        if isinstance(payload, tuple):
            return app.toast(str(payload[1]), error=True)
        done(payload)
    app.server.call(method, params, on_done)


def raw_load(app, page, ctx):
    _call(app, "preferences.raw_get", {"file": page.getters["pref_file"]()},
          lambda payload: page.set_value("pref_raw", payload["text"]))


def raw_save(app, page, ctx):
    _call(app, "preferences.raw_set", {"file": page.getters["pref_file"](), "text": page.getters["pref_raw"]()},
          lambda payload: app.toast(payload["msg"]))
