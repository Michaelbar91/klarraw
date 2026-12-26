#!/bin/sh
# Laeuft als der Benutzer PUID:PGID (Unraid: nobody:users), damit die Ergebnisse ihm gehoeren.
set -eu
umask "${UMASK:-002}"
mkdir -p "$KLARRAW_DATA"
if [ "$(id -u)" = 0 ]; then
  chown -R "$PUID:$PGID" "$KLARRAW_DATA"
  # Grafikeinheit und NPU gehoeren auf manchen Servern einer eigenen Gruppe; root (0) kommt nie dazu
  groups=
  for node in /dev/dri/renderD* /dev/accel/accel*; do
    [ -c "$node" ] || continue
    gid="$(stat -c %g "$node")"
    [ "$gid" = 0 ] || groups="${groups:+$groups,}$gid"
  done
  if [ -n "$groups" ]; then groups="--groups=$groups"; else groups=--clear-groups; fi
  exec setpriv --reuid "$PUID" --regid "$PGID" "$groups" --no-new-privs -- "$@"
fi
exec "$@"
