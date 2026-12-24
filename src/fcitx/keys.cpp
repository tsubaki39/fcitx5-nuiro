#include "engine.h"
#include <fcitx-utils/utf8.h>
#include <fcitx/addonmanager.h>
#include <fcitx/candidatelist.h>
#include <fcitx/inputcontext.h>
#include <fcitx/inputpanel.h>
#include <quickphrase_public.h>
#include <utility>

namespace nuiro {
using namespace fcitx;

bool Engine::edit(Composition &c, const Key &key) {
    auto is = [&](KeySym sym, KeySym keypad, KeyStates mods = KeyStates()) {
        return key.check(sym, mods) || key.check(keypad, mods);
    };
    if (key.check(FcitxKey_BackSpace)) {
        if (!c.selected.empty() && (*config_.undoSelection || !c.cursor)) {
            c.undo();
        } else if (c.cursor) {
            c.raw.erase(--c.cursor, 1);
        }
    } else if (key.check(FcitxKey_BackSpace, KeyState::Ctrl)) {
        if (!c.cursor) c.undo();
        auto prev = c.previous();
        c.raw.erase(prev, c.cursor - prev);
        c.cursor = prev;
    } else if (is(FcitxKey_Delete, FcitxKey_KP_Delete)) {
        if (c.cursor < c.raw.size()) c.raw.erase(c.cursor, 1);
    } else if (is(FcitxKey_Delete, FcitxKey_KP_Delete, KeyState::Ctrl)) {
        c.raw.erase(c.cursor, c.next() - c.cursor);
    } else if (is(FcitxKey_Home, FcitxKey_KP_Home)) {
        c.cursor = 0;
    } else if (is(FcitxKey_End, FcitxKey_KP_End)) {
        c.cursor = c.raw.size();
    } else if (is(FcitxKey_Left, FcitxKey_KP_Left)) {
        if (!c.cursor) c.undo();
        if (c.cursor) --c.cursor;
    } else if (is(FcitxKey_Right, FcitxKey_KP_Right)) {
        if (c.cursor < c.raw.size()) ++c.cursor;
    } else if (is(FcitxKey_Left, FcitxKey_KP_Left, KeyState::Ctrl)) {
        if (!c.cursor) c.undo();
        c.cursor = c.previous();
    } else if (is(FcitxKey_Right, FcitxKey_KP_Right, KeyState::Ctrl)) {
        c.cursor = c.next();
    } else {
        return false;
    }
    return true;
}

bool Engine::candidates(InputContext *ic, const Key &key) {
    auto *state = ic->propertyFor(&factory_);
    auto &c = state->composition;
    auto list = ic->inputPanel().candidateList();
    if (!list || list->empty()) return false;
    if (key.checkKeyList(*config_.forget) && *config_.learning &&
        !ic->capabilityFlags().testAny(CapabilityFlag::PasswordOrSensitive)) {
        if (!std::ranges::any_of(c.result.candidates, &Candidate::learned)) return true;
        c.forgetting = !c.forgetting;
        render(ic);
        return true;
    }
    auto *pages = list->toPageable();
    auto *move = list->toCursorMovable();
    if (pages && key.checkKeyList(*config_.prevPage)) {
        if (pages->hasPrev()) pages->prev();
    } else if (pages && key.checkKeyList(*config_.nextPage)) {
        if (pages->hasNext()) pages->next();
    } else if (move && key.checkKeyList(*config_.prevItem)) {
        move->prevCandidate();
    } else if (move && key.checkKeyList(*config_.nextItem)) {
        move->nextCandidate();
    } else if (key.check(FcitxKey_bracketleft) || key.check(FcitxKey_bracketright)) {
        if (c.forgetting) return true;
        auto index = list->toBulkCursor()->globalCursorIndex();
        if (index >= 0)
            choose(ic, state->revision, index, key.sym() == FcitxKey_bracketleft ? 1 : -1);
        return true;
    } else {
        int index = -1;
        if (key.checkKeyList(*config_.select))
            index = std::max(0, list->cursorIndex());
        else if (key.checkKeyList(*config_.second))
            index = 1;
        else if (key.checkKeyList(*config_.third))
            index = 2;
        else if (*config_.keypad || !key.isKeyPad())
            index = key.digitSelection();
        if (index < 0) return false;
        if (index < list->size()) list->candidate(index).select(ic);
        return true;
    }
    ic->updateUserInterface(UserInterfaceComponent::InputPanel);
    return true;
}

bool Engine::punctuation(InputContext *ic, const Key &key) {
    if (!key.isSimple()) return false;
    auto *s = ic->propertyFor(&factory_);
    char ch = static_cast<char>(key.sym());
    bool afterDigit = std::exchange(s->lastDigit, key.isDigit());
    std::string punc;
    if (*config_.punctuation) {
        auto quote = [&](bool &open, std::string_view left, std::string_view right) {
            // Cursor movement or deletion can invalidate our local toggle.
            if (auto line = precedingLine(ic)) {
                auto l = line->rfind(left), r = line->rfind(right);
                open = l != line->npos && (r == line->npos || l > r);
            }
            return std::exchange(open, !open) ? right : left;
        };
        switch (ch) {
        case '.':
        case ':':
            if (auto line = precedingLine(ic); line && !line->empty())
                afterDigit |= line->back() >= '0' && line->back() <= '9';
            if (!afterDigit) punc = ch == '.' ? "。" : "：";
            break;
        case ',':
            punc = "，";
            break;
        case '!':
            punc = "！";
            break;
        case '?':
            punc = "？";
            break;
        case ';':
            punc = "；";
            break;
        case '(':
            punc = "（";
            break;
        case ')':
            punc = "）";
            break;
        case '[':
            punc = "【";
            break;
        case ']':
            punc = "】";
            break;
        case '<':
            punc = "《";
            break;
        case '>':
            punc = "》";
            break;
        case '\\':
            punc = "、";
            break;
        case '~':
            punc = "～";
            break;
        case '^':
            punc = "……";
            break;
        case '_':
            punc = "——";
            break;
        case '"':
            punc = quote(s->doubleQuote, "“", "”");
            break;
        case '\'':
            punc = quote(s->singleQuote, "‘", "’");
            break;
        }
    }
    if (punc.empty() && *config_.fullWidth)
        punc = utf8::UCS4ToUTF8(ch == ' ' ? 0x3000 : ch + 0xfee0);
    if (punc.empty()) return false;
    commit(ic, std::move(punc));
    return true;
}

bool Engine::handleKey(InputContext *ic, const Key &key) {
    auto *s = ic->propertyFor(&factory_);
    auto &c = s->composition;
    if (ic->capabilityFlags().testAny(
            CapabilityFlags{CapabilityFlag::Password, CapabilityFlag::Disable})) {
        if (!c.raw.empty()) clear(ic);
        s->recent.clear();
        return false;
    }
    if (key.checkKeyList(*config_.togglePunctuation)) {
        punctuation_.activate(ic);
        return true;
    }
    if (key.checkKeyList(*config_.toggleWidth)) {
        width_.activate(ic);
        return true;
    }
    if (!c.raw.empty()) {
        // Selection is a synchronization point. Editing, cancellation and
        // raw commit never have to wait for an obsolete search.
        if (s->pending.valid() &&
            (key.isDigit() || key.checkKeyList(*config_.select) ||
             key.checkKeyList(*config_.second) || key.checkKeyList(*config_.third) ||
             key.checkKeyList(*config_.forget) || key.checkKeyList(*config_.prevPage) ||
             key.checkKeyList(*config_.nextPage) || key.checkKeyList(*config_.prevItem) ||
             key.checkKeyList(*config_.nextItem) ||
             (key.isSimple() && !key.isLAZ() && !key.isUAZ() && !key.check(FcitxKey_apostrophe)))) {
            finish(ic);
        }
        if (candidates(ic, key)) return true;
        if (c.forgetting) {
            if (key.check(FcitxKey_Escape) || key.check(FcitxKey_BackSpace)) {
                c.forgetting = false;
                render(ic);
            }
            return !key.hasModifier();
        }
        if (key.check(FcitxKey_Escape)) {
            clear(ic);
            return true;
        }
        if ((key.sym() == FcitxKey_Return || key.sym() == FcitxKey_KP_Enter) &&
            !key.states().testAny(KeyStates{KeyState::Alt, KeyState::Super})) {
            commit(ic, c.prefix() + c.raw);
            clear(ic);
            return true;
        }
        if (edit(c, key)) {
            refresh(ic);
            return true;
        }
    }
    if (key.isLAZ() || key.isUAZ() || (key.check(FcitxKey_apostrophe) && !c.raw.empty())) {
        if (c.code().size() == maxInput) {
            finish(ic);
            commit(ic, c.preview());
            clear(ic);
        }
        if (c.raw.empty()) {
            if (layout_ == Layout::Full && *config_.quickPhrase && key.check(FcitxKey_v) &&
                !ic->capabilityFlags().testAny(CapabilityFlag::PasswordOrSensitive)) {
                if (auto *quick = instance_->addonManager().addon("quickphrase", true)) {
                    quick->call<IQuickPhrase::trigger>(ic, "", "v", "", "", Key());
                    return true;
                }
            }
            s->context = preceding(ic);
            s->lastDigit = false;
        }
        c.raw.insert(c.cursor++, 1, static_cast<char>(key.sym()));
        refresh(ic);
        return true;
    }
    if (!c.raw.empty() && key.isSimple()) {
        auto list = ic->inputPanel().candidateList();
        if (list && !list->empty()) list->candidate(std::max(0, list->cursorIndex())).select(ic);
        if (!c.raw.empty()) return true;
    }
    if (c.raw.empty()) {
        if (punctuation(ic, key)) return true;
        s->recent.clear();
        if (!key.isSimple()) s->lastDigit = false;
    }
    return false;
}

void Engine::keyEvent(const InputMethodEntry &, KeyEvent &event) {
    if (event.isRelease() || event.key().isModifier()) return;
    if (handleKey(event.inputContext(), event.key())) event.filterAndAccept();
}
} // namespace nuiro
