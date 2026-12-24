#pragma once

#include "composition.h"
#include "config.h"
#include "history.h"
#include "worker.h"
#include <array>
#include <fcitx/action.h>
#include <fcitx/inputmethodengine.h>
#include <fcitx/instance.h>
#include <optional>

namespace nuiro {
class Engine final : public fcitx::InputMethodEngineV3 {
  public:
    explicit Engine(fcitx::Instance *instance);
    void activate(const fcitx::InputMethodEntry &, fcitx::InputContextEvent &event) override;
    void deactivate(const fcitx::InputMethodEntry &, fcitx::InputContextEvent &event) override;
    void reset(const fcitx::InputMethodEntry &, fcitx::InputContextEvent &event) override;
    void keyEvent(const fcitx::InputMethodEntry &, fcitx::KeyEvent &event) override;
    void invokeActionImpl(const fcitx::InputMethodEntry &entry,
                          fcitx::InvokeActionEvent &event) override;
    const fcitx::Configuration *getConfig() const override { return &config_; }
    void setConfig(const fcitx::RawConfig &config) override;
    void reloadConfig() override;
    void save() override;
    void choose(fcitx::InputContext *ic, uint64_t revision, size_t index, int character = 0);
    void customize(fcitx::InputContext *ic, uint64_t revision, size_t index, bool pin);

  private:
    void configure();
    void loadResources();
    void updateActions();
    void refresh(fcitx::InputContext *ic);
    void render(fcitx::InputContext *ic);
    void updatePreedit(fcitx::InputContext *ic);
    void clear(fcitx::InputContext *ic);
    void commit(fcitx::InputContext *ic, std::string text);
    void complete(fcitx::InputContext *ic);
    void finish(fcitx::InputContext *ic);
    void decorate(fcitx::InputContext *ic, State &state);
    bool handleKey(fcitx::InputContext *ic, const fcitx::Key &key);
    bool edit(Composition &c, const fcitx::Key &key);
    bool punctuation(fcitx::InputContext *ic, const fcitx::Key &key);
    bool candidates(fcitx::InputContext *ic, const fcitx::Key &key);
    std::optional<std::string_view> precedingLine(fcitx::InputContext *ic) const;
    std::string preceding(fcitx::InputContext *ic) const;

    fcitx::Instance *instance_;
    fcitx::SimpleInputContextPropertyFactory<State> factory_;
    fcitx::NuiroConfig config_;
    fcitx::KeyList digits_;
    fcitx::SimpleAction punctuation_, width_, context_;
    std::array<History, 3> histories_;
    Layout layout_ = Layout::Full;
    History &history() { return histories_.at(static_cast<size_t>(layout_)); }
    std::shared_ptr<Lexicon> lexicon_;
    std::shared_ptr<Model> model_;
    ModelFile loaded_;
    int threads_ = 0;
    std::unique_ptr<fcitx::HandlerTableEntry<fcitx::EventHandler>> capabilityWatcher_;
    Worker worker_;
};
} // namespace nuiro
