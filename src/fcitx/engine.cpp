#include "engine.h"
#include "text.h"

#include <algorithm>
#include <chrono>
#include <emoji_public.h>
#include <fcitx-config/iniparser.h>
#include <fcitx-utils/log.h>
#include <fcitx-utils/standardpaths.h>
#include <fcitx-utils/utf8.h>
#include <fcitx/addonfactory.h>
#include <fcitx/addonmanager.h>
#include <fcitx/candidatelist.h>
#include <fcitx/inputcontext.h>
#include <fcitx/inputcontextmanager.h>
#include <fcitx/inputpanel.h>
#include <fcitx/statusarea.h>
#include <fcitx/userinterfacemanager.h>
#include <spell_public.h>

namespace nuiro {
using namespace fcitx;

namespace {
constexpr auto configFile = "conf/nuiro.conf";

bool sensitive(InputContext *ic) {
    return ic->capabilityFlags().testAny(CapabilityFlag::PasswordOrSensitive);
}

History loadHistory(const char *name) {
    return History(StandardPaths::global().userDirectory(StandardPathsType::PkgData) / "nuiro" /
                   name);
}

std::string locate(const char *file) {
    return StandardPaths::global()
        .locate(StandardPathsType::PkgData, std::string("nuiro/dicts/") + file)
        .string();
}

class Word final : public CandidateWord {
  public:
    Word(Engine &owner, std::string text, uint64_t revision, size_t index, bool learned)
        : CandidateWord(Text(std::move(text))), owner(owner), revision(revision), index(index),
          learned(learned) {}
    void select(InputContext *ic) const override { owner.choose(ic, revision, index); }
    Engine &owner;
    uint64_t revision;
    size_t index;
    bool learned;
};

class WordActions final : public ActionableCandidateList {
  public:
    explicit WordActions(InputContext *ic) : ref_(ic->watch()) {}
    bool hasAction(const CandidateWord &word) const override {
        return dynamic_cast<const Word *>(&word) != nullptr;
    }
    std::vector<CandidateAction> candidateActions(const CandidateWord &item) const override {
        auto *word = dynamic_cast<const Word *>(&item);
        if (!word) return {};
        std::vector<CandidateAction> actions(1);
        actions[0].setId(1);
        actions[0].setText(_("Pin candidate"));
        if (word->learned) {
            actions.emplace_back().setId(2);
            actions.back().setText(_("Forget word"));
        }
        return actions;
    }
    void triggerAction(const CandidateWord &item, int id) override {
        auto *ic = ref_.get();
        auto *word = dynamic_cast<const Word *>(&item);
        if (ic && word && (id == 1 || id == 2)) {
            word->owner.customize(ic, word->revision, word->index, id == 1);
        }
    }

  private:
    TrackableObjectReference<InputContext> ref_;
};
} // namespace

Engine::Engine(Instance *instance)
    : instance_(instance), histories_{loadHistory("history"), loadHistory("history-ziranma"),
                                      loadHistory("history-xiaohe")},
      worker_(instance->eventLoop()) {
    instance_->inputContextManager().registerProperty("nuiro", &factory_);
    for (char c : std::string("1234567890"))
        digits_.emplace_back(static_cast<KeySym>(c));
    auto toggle = [this](SimpleAction &action, const char *name, Option<bool> &option) {
        action.setCheckable(true);
        action.connect<SimpleAction::Activated>([this, &option, &action](InputContext *ic) {
            option.setValue(!*option);
            updateActions();
            action.update(ic);
            if (&action == &context_) {
                auto *state = ic->propertyFor(&factory_);
                state->recent.clear();
                state->context = preceding(ic);
                if (!state->composition.raw.empty()) refresh(ic);
            }
            safeSaveAsIni(config_, configFile);
        });
        instance_->userInterfaceManager().registerAction(name, &action);
    };
    toggle(punctuation_, "nuiro-punctuation", config_.punctuation);
    toggle(width_, "nuiro-fullwidth", config_.fullWidth);
    toggle(context_, "nuiro-context", config_.useContext);
    capabilityWatcher_ = instance_->watchEvent<EventType::InputContextCapabilityChanged>(
        EventWatcherPhase::PostInputMethod, [this](CapabilityChangedEvent &event) {
            auto *ic = event.inputContext();
            auto *s = ic->propertyFor(&factory_);
            if (event.oldFlags().testAny(CapabilityFlag::PasswordOrSensitive) != sensitive(ic)) {
                s->recent.clear();
                s->doubleQuote = s->singleQuote = s->lastDigit = false;
                if (!s->composition.raw.empty()) clear(ic);
            } else if (!s->composition.raw.empty() &&
                       event.oldFlags().test(CapabilityFlag::Preedit) !=
                           event.newFlags().test(CapabilityFlag::Preedit)) {
                refresh(ic);
            }
        });
    reloadConfig();
}

void Engine::updateActions() {
    punctuation_.setChecked(*config_.punctuation);
    punctuation_.setIcon(*config_.punctuation ? "fcitx-punc-active" : "fcitx-punc-inactive");
    punctuation_.setShortText(_("Chinese punctuation"));
    punctuation_.setHotkey(*config_.togglePunctuation);
    width_.setChecked(*config_.fullWidth);
    width_.setIcon(*config_.fullWidth ? "fcitx-fullwidth-active" : "fcitx-fullwidth-inactive");
    width_.setShortText(_("Fullwidth characters"));
    width_.setHotkey(*config_.toggleWidth);
    context_.setChecked(*config_.useContext);
    context_.setIcon("fcitx-nuiro");
    context_.setShortText(_("Context-aware conversion"));
    context_.setLongText(_("Use preceding text for conversion"));
}

void Engine::configure() {
    updateActions();
    auto previous = std::exchange(layout_, *config_.layout);
    loadResources();
    instance_->inputContextManager().foreach ([this, previous](InputContext *ic) {
        auto *s = ic->propertyFor(&factory_);
        if (!*config_.useContext) s->recent.clear();
        if (!s->composition.raw.empty()) {
            if (layout_ != previous) {
                while (!s->composition.selected.empty())
                    s->composition.undo();
            }
            s->context = preceding(ic);
            s->composition.forgetting = false;
            refresh(ic);
        }
        return true;
    });
}

void Engine::loadResources() {
    const auto &fuzzy = *config_.fuzzy;
    SpellingOptions opt{*config_.abbreviation, *config_.completion, *fuzzy.typo, *fuzzy.retroflex,
                        *fuzzy.nasal,          *fuzzy.nl,           *fuzzy.fh,   layout_,
                        *config_.spell};
    auto base = locate("ice.nuiro");
    auto extra = *config_.moegirl ? locate("moegirl.nuiro") : std::string{};
    try {
        lexicon_ = std::make_shared<Lexicon>(base, extra, opt);
    } catch (const std::exception &e) {
        FCITX_WARN() << "Nuiro: " << e.what();
        lexicon_.reset();
        if (!extra.empty()) {
            try {
                lexicon_ = std::make_shared<Lexicon>(base, "", opt);
            } catch (const std::exception &error) {
                FCITX_ERROR() << "Nuiro: " << error.what();
            }
        }
    }
    auto &files = config_.model.annotation().files;
    files = discover(StandardPaths::global().directories(StandardPathsType::PkgData));
    auto candidates = files;
    std::stable_partition(candidates.begin(), candidates.end(), [this](const auto &file) {
        return file.id == *config_.model || file.name == *config_.model;
    });
    for (const auto &file : candidates) {
        if (model_ && file == loaded_ && *config_.threads == threads_) return;
        try {
            model_ = std::make_shared<Model>(file, *config_.threads);
            loaded_ = file;
            threads_ = *config_.threads;
            FCITX_INFO() << "Nuiro: " << file.name << " (" << model_->layers() << " layers, "
                         << model_->vocabularySize() << " tokens, " << threads_ << " threads)";
            return;
        } catch (const std::exception &e) {
            FCITX_ERROR() << "Nuiro: " << e.what();
        }
    }
    model_.reset();
    FCITX_ERROR() << "Nuiro: no usable language model";
}

void Engine::reloadConfig() {
    readAsIni(config_, configFile);
    configure();
}

void Engine::setConfig(const RawConfig &config) {
    config_.load(config, true);
    safeSaveAsIni(config_, configFile);
    configure();
}

void Engine::save() {
    for (auto &h : histories_) {
        if (!h.save()) FCITX_WARN() << "Nuiro: could not save corrections";
    }
}

void Engine::activate(const InputMethodEntry &, InputContextEvent &event) {
    auto *ic = event.inputContext();
    for (auto *action : {&punctuation_, &width_, &context_}) {
        ic->statusArea().addAction(StatusGroup::InputMethod, action);
    }
}

void Engine::deactivate(const InputMethodEntry &entry, InputContextEvent &event) {
    auto *ic = event.inputContext();
    auto &c = ic->propertyFor(&factory_)->composition;
    if (event.type() == EventType::InputContextSwitchInputMethod && !c.raw.empty() &&
        !sensitive(ic) &&
        static_cast<InputContextSwitchInputMethodEvent &>(event).reason() !=
            InputMethodSwitchedReason::CapabilityChanged) {
        if (*config_.switching == NuiroSwitch::Raw) ic->commitString(c.prefix() + c.raw);
        if (*config_.switching == NuiroSwitch::Default) {
            finish(ic);
            ic->commitString(c.preview());
        }
    }
    reset(entry, event);
}

void Engine::clear(InputContext *ic) {
    auto *s = ic->propertyFor(&factory_);
    s->composition = {};
    s->context.clear();
    s->cancel();
    ic->inputPanel().reset();
    ic->updatePreedit();
    ic->updateUserInterface(UserInterfaceComponent::InputPanel);
}

void Engine::reset(const InputMethodEntry &, InputContextEvent &event) {
    auto *ic = event.inputContext();
    auto *s = ic->propertyFor(&factory_);
    s->recent.clear();
    s->doubleQuote = s->singleQuote = s->lastDigit = false;
    clear(ic);
}

std::optional<std::string_view> Engine::precedingLine(InputContext *ic) const {
    if (!*config_.useContext || sensitive(ic) ||
        !ic->capabilityFlags().test(CapabilityFlag::SurroundingText))
        return {};
    const auto &text = ic->surroundingText();
    if (!text.isValid()) return {};
    auto cursor = std::min(text.anchor(), text.cursor());
    if (!cursor) return std::string_view{};
    auto bytes = utf8::ncharByteLength(text.text().begin(), cursor);
    auto before = std::string_view(text.text()).substr(0, bytes);
    return before.substr(before.find_last_of("\r\n") + 1);
}

std::string Engine::preceding(InputContext *ic) const {
    if (!*config_.useContext || sensitive(ic)) return {};
    if (auto line = precedingLine(ic))
        return std::string(tail(*line, model_ ? model_->contextLength() : 0));
    return ic->propertyFor(&factory_)->recent;
}

void Engine::commit(InputContext *ic, std::string text) {
    auto *s = ic->propertyFor(&factory_);
    if (sensitive(ic) || !*config_.useContext) {
        s->recent.clear();
    } else {
        s->recent += text;
        s->recent = tail(s->recent, model_ ? model_->contextLength() : 0);
    }
    ic->commitString(text);
}

void Engine::complete(InputContext *ic) {
    auto &c = ic->propertyFor(&factory_)->composition;
    auto text = c.prefix();
    if (*config_.learning && !sensitive(ic)) {
        bool changed = false;
        for (const auto &word : c.selected) {
            if (word.corrected) {
                history().remember(word.code, word.text);
                changed = true;
            }
        }
        if (changed && c.selected.size() > 1) history().remember(c.code(), text);
    }
    commit(ic, std::move(text));
    clear(ic);
}

void Engine::choose(InputContext *ic, uint64_t revision, size_t index, int character) {
    auto *s = ic->propertyFor(&factory_);
    auto &c = s->composition;
    if (revision != s->revision || index >= c.result.candidates.size()) return;
    if (c.forgetting) {
        customize(ic, revision, index, false);
        return;
    }
    auto choice = c.result.candidates[index];
    if (character) {
        std::string_view text(choice.text);
        choice.text = character < 0 ? tail(text, 1) : popChar(text);
    }
    c.select(std::move(choice), index != 0 && !character);
    if (c.raw.empty())
        complete(ic);
    else
        refresh(ic);
}

void Engine::customize(InputContext *ic, uint64_t revision, size_t index, bool pin) {
    auto *s = ic->propertyFor(&factory_);
    auto &c = s->composition;
    if (sensitive(ic) || !*config_.learning || revision != s->revision ||
        index >= c.result.candidates.size())
        return;
    auto &choice = c.result.candidates[index];
    auto code = c.raw.substr(0, choice.consumed);
    if (pin)
        history().remember(code, choice.text, true);
    else
        history().forget(code, choice.text);
    c.forgetting = false;
    refresh(ic);
}

void Engine::decorate(InputContext *ic, State &state) {
    auto &c = state.composition;
    auto input = c.query();
    c.boundaries = c.result.boundaries;
    if (input.size() != c.raw.size() && lexicon_) {
        auto graph = lexicon_->split(c.raw);
        if (!graph.empty()) {
            c.boundaries.clear();
            for (auto &seg : graph.best)
                c.boundaries.push_back(seg.end);
        }
    }
    auto &items = c.result.candidates;
    bool latin = items.empty();
    if (latin) items.push_back({std::string(input), input.size()});
    if (!c.result.mixed && !sensitive(ic) && *config_.spell && layout_ == Layout::Full &&
        input.size() >= 3 && input.size() <= 24 && input.find('\'') == input.npos) {
        if (auto *spell = instance_->addonManager().addon("spell", true)) {
            auto hints = spell->call<ISpell::hintWithProvider>("en", SpellProvider::Custom,
                                                               std::string(input), 2);
            size_t pos = latin ? 1
                               : (c.result.incomplete && input.size() >= 4
                                      ? 0
                                      : std::min<size_t>(items.size(), 5));
            for (auto &hint : hints) {
                if ((latin && hint == input) || (!latin && hint != input)) continue;
                items.insert(items.begin() + pos++, {hint, input.size()});
            }
        }
    }
    if (!latin && *config_.emoji && items[0].consumed == input.size() &&
        charCount(items[0].text) > 1) {
        if (auto *emoji = instance_->addonManager().addon("emoji", true)) {
            auto &matches = emoji->call<IEmoji::query>("zh", items[0].text, false);
            if (!matches.empty()) {
                items.insert(items.begin() + std::min<size_t>(2, items.size()),
                             {matches[0], input.size()});
            }
        }
    }
    if (*config_.learning && !sensitive(ic)) history().promote(input, items);
}

void Engine::refresh(InputContext *ic) {
    auto *s = ic->propertyFor(&factory_);
    if (s->composition.raw.empty()) {
        if (s->composition.selected.empty())
            clear(ic);
        else
            complete(ic);
        return;
    }
    s->cancel();
    auto &c = s->composition;
    c.result = {};
    if (!model_ || !lexicon_) {
        decorate(ic, *s);
        render(ic);
        return;
    }
    const bool privateInput = sensitive(ic);
    auto context = (*config_.useContext && !privateInput ? s->context : std::string{}) + c.prefix();
    s->stop = {};
    SearchOptions options{*config_.beam, *config_.sentences, *config_.moegirl, s->stop.get_token(),
                          *config_.pageSize};
    s->pending = worker_.submit(
        [lexicon = lexicon_, model = model_, raw = std::string(c.query()),
         context = std::move(context), options, privateInput] {
            if (options.stop.stop_requested()) return Result{};
            try {
                auto result = Decoder(*lexicon, *model).decode(raw, context, options);
                if (privateInput) model->clear();
                return result;
            } catch (...) {
                model->clear();
                throw;
            }
        },
        [this, ref = ic->watch(), revision = s->revision] {
            if (auto *target = ref.get();
                target && target->propertyFor(&factory_)->revision == revision) {
                finish(target);
            }
        });
    // Keep the last list visible during a slow search. cancel() already
    // invalidated its revision, so it cannot select or modify a word.
    if (s->pending.wait_for(std::chrono::milliseconds(4)) == std::future_status::ready) {
        finish(ic);
    } else {
        c.boundaries.clear();
        auto graph = lexicon_->split(c.raw);
        if (!graph.empty()) {
            for (auto &seg : graph.best)
                c.boundaries.push_back(seg.end);
        }
        updatePreedit(ic);
    }
}

void Engine::finish(InputContext *ic) {
    auto *s = ic->propertyFor(&factory_);
    if (!s->pending.valid()) return;
    try {
        s->composition.result = s->pending.get();
    } catch (const std::exception &e) {
        FCITX_ERROR() << "Nuiro: " << e.what();
    }
    decorate(ic, *s);
    render(ic);
}

void Engine::updatePreedit(InputContext *ic) {
    auto &panel = ic->inputPanel();
    auto *s = ic->propertyFor(&factory_);
    auto &c = s->composition;
    const bool pending = s->pending.valid();
    auto [value, pos] = c.preedit();
    auto mode = ic->capabilityFlags().test(CapabilityFlag::Preedit) ? *config_.preedit
                                                                    : NuiroPreedit::Panel;
    const bool updatePanel = !pending || mode != NuiroPreedit::Pinyin || !panel.preedit().empty();
    if (mode == NuiroPreedit::Pinyin) {
        panel.setPreedit({});
    } else {
        Text display(value);
        display.setCursor(pos);
        panel.setPreedit(display);
    }

    // The panel shows the edited spelling. Keep the inline preview in
    // sync with the visible candidates until the search finishes.
    const bool keepPreview = pending && mode == NuiroPreedit::Preview && panel.candidateList();
    if (mode == NuiroPreedit::Panel) {
        panel.setClientPreedit({});
    } else if (!keepPreview) {
        if (mode == NuiroPreedit::Preview) {
            value = c.preview();
            pos = c.prefix().size();
        }
        Text embedded(value, TextFormatFlag::Underline);
        embedded.setCursor(*config_.fixCursor ? 0 : pos);
        panel.setClientPreedit(embedded);
    }
    if (!keepPreview) ic->updatePreedit();
    if (updatePanel) ic->updateUserInterface(UserInterfaceComponent::InputPanel);
}

void Engine::render(InputContext *ic) {
    auto *s = ic->propertyFor(&factory_);
    auto &c = s->composition;
    auto &panel = ic->inputPanel();
    panel.reset();
    ++s->revision;
    auto list = std::make_unique<CommonCandidateList>();
    list->setSelectionKey(digits_);
    list->setPageSize(*config_.pageSize);
    list->setCursorIncludeUnselected(false);
    list->setCursorPositionAfterPaging(CursorPositionAfterPaging::ResetToFirst);
    bool learning = *config_.learning && !sensitive(ic);
    if (learning) list->setActionableImpl(std::make_unique<WordActions>(ic));
    for (size_t i = 0; i < c.result.candidates.size(); ++i) {
        auto &word = c.result.candidates[i];
        if (c.forgetting && !word.learned) continue;
        list->append<Word>(*this, word.text, s->revision, i, word.learned);
    }
    list->setGlobalCursorIndex(0);
    panel.setCandidateList(std::move(list));
    if (!lexicon_ || !model_)
        panel.setAuxUp(Text(_("Nuiro requires a base dictionary and a language model")));
    else if (c.forgetting)
        panel.setAuxUp(Text(_("Select a learned word to forget")));
    updatePreedit(ic);
}

void Engine::invokeActionImpl(const InputMethodEntry &entry, InvokeActionEvent &event) {
    auto *ic = event.inputContext();
    auto &c = ic->propertyFor(&factory_)->composition;
    if (!c.raw.empty() && *config_.preedit == NuiroPreedit::Pinyin &&
        event.action() == InvokeActionEvent::Action::LeftClick && event.cursor() >= 0 &&
        size_t(event.cursor()) <= charCount(ic->inputPanel().clientPreedit().toString())) {
        event.filter();
        c.moveDisplayCursor(event.cursor());
        refresh(ic);
        return;
    }
    InputMethodEngineV3::invokeActionImpl(entry, event);
}

class Factory final : public AddonFactory {
  public:
    AddonInstance *create(AddonManager *manager) override {
        registerDomain(FCITX_GETTEXT_DOMAIN, NUIRO_LOCALEDIR);
        return new Engine(manager->instance());
    }
};
} // namespace nuiro

FCITX_ADDON_FACTORY_V2(nuiro, nuiro::Factory)
