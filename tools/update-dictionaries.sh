#!/usr/bin/env bash
# Run as a regular Arch Linux user with base-devel, git and jq installed.
set -euo pipefail

cd "$(dirname "$0")/../arch"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# Build in isolation so a failed update leaves both packages untouched.
for pkg in nuiro-ice nuiro-moegirl; do
    mkdir "$work/$pkg"
    cp "$pkg/PKGBUILD" "$work/$pkg/"
done
cp nuiro-moegirl/NOTICE "$work/nuiro-moegirl/"

build_update() {
    local version=$1 release=$2 checksum=$3
    echo "Updating $pkgname to $version-$release"
    # Only the first source is the dictionary. Keep the tool and NOTICE pinned.
    sed -i -e "s/^pkgver=.*/pkgver=$version/" \
           -e "s/^pkgrel=.*/pkgrel=$release/" \
           -e "/^sha256sums=/s/${sha256sums[0]}/$checksum/" PKGBUILD
    makepkg --noconfirm
    makepkg --printsrcinfo > .SRCINFO
}

update_ice() (
    cd "$work/nuiro-ice"
    # shellcheck source=arch/nuiro-ice/PKGBUILD
    source ./PKGBUILD

    # Ignore upstream changes outside the files consumed by build().
    git clone --quiet --filter=blob:none --no-checkout --single-branch --no-tags "$url" upstream
    read -r commit version < <(git -C upstream log -1 --format='%H %cd' --date=format:%Y%m%d -- \
        en_dicts/en_ext.dict.yaml cn_dicts/{8105,base,ext,others,41448}.dict.yaml)
    if [[ $commit == "$_commit" || $version -lt $pkgver ]]; then
        return
    fi
    if ! git -C upstream merge-base --is-ancestor "$_commit" "$commit"; then
        echo "Refusing to replace $_commit with a non-descendant Rime Ice commit ($commit)." >&2
        exit 1
    fi

    release=1
    if [[ $version == "$pkgver" ]]; then
        release=$((pkgrel + 1))
    fi
    sed -i "s/^_commit=.*/_commit=$commit/" PKGBUILD
    archive="rime-ice-$commit.tar.gz"
    curl -fsSL --retry 3 --retry-all-errors -o "$archive" "$url/archive/$commit.tar.gz"
    checksum=$(sha256sum "$archive")
    build_update "$version" "$release" "${checksum%% *}"
)

update_moegirl() (
    cd "$work/nuiro-moegirl"
    # shellcheck source=arch/nuiro-moegirl/PKGBUILD
    source ./PKGBUILD

    # CI supplies the authenticated API response without exposing its token.
    release=${MOEGIRL_RELEASE:-$(curl -fsSL --retry 3 https://api.github.com/repos/outloudvi/mw2fcitx/releases/latest)}
    version=$(jq -er '.tag_name' <<< "$release")
    if [[ ! $version =~ ^[0-9]{8}$ ]] || ! date -d "$version" >/dev/null; then
        echo "Expected a YYYYMMDD release tag for mw2fcitx." >&2
        exit 1
    fi
    if [[ $version -le $pkgver ]]; then
        return
    fi
    digest=$(jq -r '.assets[] | select(.name == "moegirl.dict.yaml") | .digest' <<< "$release")
    if [[ ! $digest =~ ^sha256:[0-9a-f]{64}$ ]]; then
        echo "Missing or invalid SHA-256 for moegirl.dict.yaml in release $version." >&2
        exit 1
    fi
    build_update "$version" 1 "${digest#sha256:}"
)

update_ice
update_moegirl
for pkg in nuiro-ice nuiro-moegirl; do
    if [[ -f $work/$pkg/.SRCINFO ]]; then
        cp "$work/$pkg"/{PKGBUILD,.SRCINFO} "$pkg/"
    fi
done
